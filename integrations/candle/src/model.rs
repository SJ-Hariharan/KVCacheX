//! The llama2.c transformer from `candle-transformers` 0.11.1 (`models::llama2_c`) with its KV
//! cache replaced by a KVCacheX [`PagedKvCache`].
//!
//! Why this file exists: Candle's model keeps K/V in a per-layer tensor that grows with
//! `Tensor::cat`, inside a private attention layer, and offers no hook to supply K/V from
//! elsewhere. To run the same model on KVCacheX-managed state, the forward pass is re-expressed
//! here. It loads the **same weights by the same names** from the same `VarBuilder` and uses the
//! same Candle layers and ops in the same order; only the cache read/write differs:
//!
//! * new K/V of each layer are written into the sequence's paged blocks (`write_range`);
//! * attention reads the sequence's K/V back from its block table, in position order
//!   (`read_range_into`), and runs Candle's dense attention on it.
//!
//! Where K/V live is abstracted by [`KvTensors`]: on the CPU, host buffers in `CpuKvStorage`; with
//! feature `cuda` (see `crate::cuda`), device buffers in `CudaKvStorage`, written and gathered with
//! device-to-device copies on Candle's own CUDA stream. On CUDA, attention by default reads K/V
//! straight from the paged blocks through the block table (`kvx-paged-attention`, no gather); the
//! alternative (and the CPU path) gathers the sequence's K/V into a contiguous buffer each step, as
//! Candle's `Tensor::cat` cache does, and runs Candle's dense attention ([`KvState`]).

use std::borrow::Cow;

use candle_core::{CpuStorage, DType, Device, IndexOp, Module, Result, Storage, Tensor, D};
use candle_nn::{embedding, linear_no_bias as linear, rms_norm, Embedding, Linear, RmsNorm, VarBuilder};
use candle_transformers::models::llama2_c::{Cache, Config};
use kvcachex::{
    geometry::ModelGeometry, AttendPool, AttendScratch, AttentionOptions, AttentionParams, CpuKvStorage,
    KvStorage, PagedKvCache, SeqId,
};

/// Moves K/V between Candle tensors and a KVCacheX cache.
pub trait KvTensors {
    /// Leading positions of `seq` whose K/V are already present.
    fn computed(&self, seq: SeqId) -> Result<usize>;
    /// Stores `k`, `v` of shape `(1, n, kv_heads, head_dim)` at positions `start..start + n`.
    fn write(&mut self, seq: SeqId, start: usize, layer: u32, k: &Tensor, v: &Tensor) -> Result<()>;
    /// Attention computed **in place on the paged K/V** (no gather): for queries `q` of shape
    /// `(1, n, n_heads, head_dim)` at positions `index_pos..index_pos + n` (causal), returns
    /// `(1, n, n_heads, head_dim)`. `Ok(None)` means this backend has no such path, and the
    /// caller gathers K/V and runs dense attention instead.
    fn attend(&mut self, _seq: SeqId, _q: &Tensor, _index_pos: usize, _layer: u32) -> Result<Option<Tensor>> {
        Ok(None)
    }
    /// Returns K and V of positions `0..len`, each `(1, len, kv_heads, head_dim)`, on `device`.
    fn gather(
        &mut self,
        seq: SeqId,
        len: usize,
        layer: u32,
        dims: (usize, usize),
        device: &Device,
    ) -> Result<(Tensor, Tensor)>;
}

pub(crate) fn computed_of<S: KvStorage>(c: &PagedKvCache<S>, seq: SeqId) -> Result<usize> {
    c.manager().computed(seq).map_err(kvx)
}

/// A KVCacheX cache plus what the attention backends keep across forward passes.
///
/// On CUDA, attention by default reads K/V **directly from the paged pool** through the block
/// table (`paged`, the `kvx-paged-attention` kernel). With paged attention off, it gathers each
/// layer's K/V into one long-lived device buffer per layer (shape `(2, capacity, kv_heads,
/// head_dim)`, K then V), overwritten in place on Candle's stream, and runs Candle's dense
/// attention. The CPU path always gathers into fresh host buffers.
#[derive(Debug)]
pub struct KvState<S: KvStorage> {
    pub cache: PagedKvCache<S>,
    /// Use the backend's paged-attention path when it has one (CUDA or zero-copy CPU SIMD).
    pub paged_attention: bool,
    /// Reusable scratch buffers for zero-allocation CPU `attend_fast`.
    pub(crate) scratch: AttendScratch,
    /// Optional persistent thread pool for multi-threaded CPU decode (`attend_with_pool`).
    pub(crate) pool: Option<AttendPool>,
    #[cfg(feature = "cuda")]
    pub(crate) paged: Option<kvx_paged_attention::PagedAttention>,
    #[cfg_attr(not(feature = "cuda"), allow(dead_code))]
    pub(crate) gather: Vec<Option<Tensor>>,
    #[cfg_attr(not(feature = "cuda"), allow(dead_code))]
    pub(crate) gather_capacity: usize,
    pub(crate) gather_allocations: usize,
}

impl<S: KvStorage> KvState<S> {
    /// `capacity` is the number of positions each layer's gather buffer holds (the model's
    /// context length); a longer gather grows the buffer.
    pub fn new(cache: PagedKvCache<S>, num_layers: usize, capacity: usize) -> Self {
        Self {
            cache,
            paged_attention: false,
            scratch: AttendScratch::new(),
            pool: None,
            #[cfg(feature = "cuda")]
            paged: None,
            gather: vec![None; num_layers],
            gather_capacity: capacity,
            gather_allocations: 0,
        }
    }

    /// Configures the persistent CPU attention worker pool (`threads <= 1` disables pooling).
    pub fn set_attend_threads(&mut self, threads: usize) {
        self.pool = (threads > 1).then(|| AttendPool::new(threads));
    }

    /// How many gather buffers have been allocated so far (at most one per layer while no gather
    /// exceeds the capacity).
    pub fn gather_allocations(&self) -> usize {
        self.gather_allocations
    }
}

/// Storage backends whose values live in host memory: kept for API compatibility.
pub trait HostKv: KvStorage {}
impl HostKv for CpuKvStorage {}

/// Borrows a contiguous CPU F32 tensor's backing slice without copying, falling back to `to_vec1`
/// only when the tensor is non-contiguous.
fn as_f32_slice(t: &Tensor) -> Result<Cow<'_, [f32]>> {
    if t.is_contiguous() {
        let (storage, layout) = t.storage_and_layout();
        if let Storage::Cpu(CpuStorage::F32(v)) = &*storage {
            let start = layout.start_offset();
            let len = layout.shape().elem_count();
            // Return owned slice only if storage lock cannot outlive `storage` guard;
            // we pass a closure in `with_f32_slice` below for true zero-copy borrowing.
            let _ = (v, start, len);
        }
    }
    Ok(Cow::Owned(t.flatten_all()?.to_vec1::<f32>()?))
}

fn with_f32_slice<R>(t: &Tensor, f: impl FnOnce(&[f32]) -> Result<R>) -> Result<R> {
    if t.is_contiguous() {
        let (storage, layout) = t.storage_and_layout();
        if let Storage::Cpu(CpuStorage::F32(v)) = &*storage {
            let start = layout.start_offset();
            let len = layout.shape().elem_count();
            return f(&v[start..start + len]);
        }
    }
    let owned = as_f32_slice(t)?;
    f(&owned)
}

/// Host-memory K/V (zero-copy SIMD HND paged attention + optional persistent `AttendPool`).
impl KvTensors for KvState<CpuKvStorage> {
    fn computed(&self, seq: SeqId) -> Result<usize> {
        computed_of(&self.cache, seq)
    }

    /// With paged attention on: zero-copy `attend_fast` / `attend_with_pool` directly over
    /// `CpuKvStorage` blocks (HND + hardware SIMD when `--features simd` is enabled).
    fn attend(&mut self, seq: SeqId, q: &Tensor, index_pos: usize, layer: u32) -> Result<Option<Tensor>> {
        if !self.paged_attention {
            return Ok(None);
        }
        let (b, n, nh, hd) = q.dims4()?;
        let l = self.cache.storage().layout();
        let p = AttentionParams {
            num_heads: nh,
            num_kv_heads: l.width / hd,
            head_dim: hd,
            scale: 1.0 / (hd as f32).sqrt(),
            window: None,
        };
        let opts = AttentionOptions::from_params(p);
        let cache = &self.cache;
        let scratch = &mut self.scratch;
        let pool = self.pool.as_ref();
        let out = with_f32_slice(q, |qv| {
            let mut out = vec![0f32; qv.len()];
            if n == 1 && index_pos >= 128 {
                if let Some(pool) = pool {
                    cache
                        .attend_with_pool(seq, layer, index_pos, qv, &mut out, &opts, pool)
                        .map_err(kvx)?;
                    return Ok(out);
                }
            }
            cache
                .attend_fast(seq, layer, index_pos, qv, &mut out, &opts, scratch)
                .map_err(kvx)?;
            Ok(out)
        })?;
        Ok(Some(Tensor::from_vec(out, (b, n, nh, hd), q.device())?))
    }

    fn write(&mut self, seq: SeqId, start: usize, layer: u32, k: &Tensor, v: &Tensor) -> Result<()> {
        let cache = &mut self.cache;
        with_f32_slice(k, |kw| {
            with_f32_slice(v, |vw| cache.write_range(seq, start, layer, kw, vw).map_err(kvx))
        })
    }

    fn gather(
        &mut self,
        seq: SeqId,
        len: usize,
        layer: u32,
        (kv_heads, head_dim): (usize, usize),
        device: &Device,
    ) -> Result<(Tensor, Tensor)> {
        let n = len * kv_heads * head_dim;
        let (mut kb, mut vb) = (vec![0f32; n], vec![0f32; n]);
        self.cache
            .read_range_into(seq, 0, layer, &mut kb, &mut vb)
            .map_err(kvx)?;
        Ok((
            Tensor::from_vec(kb, (1, len, kv_heads, head_dim), device)?,
            Tensor::from_vec(vb, (1, len, kv_heads, head_dim), device)?,
        ))
    }
}

/// The KVCacheX geometry of a llama2.c config (f32 K/V, one entry per layer).
pub fn geometry(cfg: &Config) -> ModelGeometry {
    ModelGeometry {
        name: "llama2.c".into(),
        num_layers: cfg.n_layers as u32,
        num_query_heads: cfg.n_heads as u32,
        num_kv_heads: cfg.n_kv_heads as u32,
        head_dim: (cfg.dim / cfg.n_heads) as u32,
        dtype: kvcachex::DType::F32,
    }
}

pub(crate) fn kvx(e: kvcachex::CacheError) -> candle_core::Error {
    candle_core::Error::Msg(format!("kvcachex: {e}"))
}

fn silu(xs: &Tensor) -> Result<Tensor> {
    xs / (xs.neg()?.exp()? + 1.0)?
}

#[derive(Debug, Clone)]
struct Attention {
    q_proj: Linear,
    k_proj: Linear,
    v_proj: Linear,
    o_proj: Linear,
    n_head: usize,
    n_kv_head: usize,
    head_dim: usize,
}

#[derive(Debug, Clone)]
struct Block {
    rms_1: RmsNorm,
    attn: Attention,
    rms_2: RmsNorm,
    gate: Linear,
    up: Linear,
    down: Linear,
}

/// The llama2.c model whose attention reads and writes K/V through a [`PagedKvCache`].
#[derive(Debug, Clone)]
pub struct PagedLlama {
    wte: Embedding,
    blocks: Vec<Block>,
    ln_f: RmsNorm,
    lm_head: Linear,
    cos: Tensor,
    sin: Tensor,
    pub config: Config,
}

/// What one forward pass did with the cache.
#[derive(Debug, Clone, Copy, Default)]
pub struct ForwardInfo {
    /// Positions whose K/V this pass wrote into KVCacheX.
    pub written: usize,
    /// Positions whose K/V this pass read back for attention (per layer).
    pub attended: usize,
}

impl PagedLlama {
    /// Loads the same weights as `candle_transformers::models::llama2_c::Llama::load(vb, cfg)`;
    /// `rope` is Candle's own cache, used only for its RoPE tables.
    pub fn load(vb: VarBuilder, cfg: Config, rope: &Cache) -> Result<Self> {
        let size_q = (cfg.dim / cfg.n_heads) * cfg.n_heads;
        let size_kv = (cfg.dim / cfg.n_heads) * cfg.n_kv_heads;
        let mut blocks = Vec::with_capacity(cfg.n_layers);
        for i in 0..cfg.n_layers {
            let vb = vb.pp(format!("model.layers.{i}"));
            let a = vb.pp("self_attn");
            let m = vb.pp("mlp");
            blocks.push(Block {
                rms_1: rms_norm(cfg.dim, cfg.norm_eps, vb.pp("input_layernorm"))?,
                attn: Attention {
                    q_proj: linear(cfg.dim, size_q, a.pp("q_proj"))?,
                    k_proj: linear(cfg.dim, size_kv, a.pp("k_proj"))?,
                    v_proj: linear(cfg.dim, size_kv, a.pp("v_proj"))?,
                    o_proj: linear(size_q, cfg.dim, a.pp("o_proj"))?,
                    n_head: cfg.n_heads,
                    n_kv_head: cfg.n_kv_heads,
                    head_dim: cfg.dim / cfg.n_heads,
                },
                rms_2: rms_norm(cfg.dim, cfg.norm_eps, vb.pp("post_attention_layernorm"))?,
                gate: linear(cfg.dim, cfg.hidden_dim, m.pp("gate_proj"))?,
                up: linear(cfg.dim, cfg.hidden_dim, m.pp("up_proj"))?,
                down: linear(cfg.hidden_dim, cfg.dim, m.pp("down_proj"))?,
            });
        }
        Ok(Self {
            wte: embedding(cfg.vocab_size, cfg.dim, vb.pp("model.embed_tokens"))?,
            lm_head: linear(cfg.dim, cfg.vocab_size, vb.pp("lm_head"))?,
            ln_f: rms_norm(cfg.dim, cfg.norm_eps, vb.pp("model.norm"))?,
            blocks,
            cos: rope.cos.clone(),
            sin: rope.sin.clone(),
            config: cfg,
        })
    }

    /// Runs `tokens` (positions `index_pos..index_pos + n`) of sequence `seq` and returns logits
    /// of shape `(1, n, vocab)`. Positions the cache already holds as computed (prefix-cache
    /// hits) are read, not written; every other position is written. The caller marks the
    /// positions computed afterwards (`PagedKvCache::mark_computed`).
    pub fn forward<C: KvTensors>(
        &self,
        tokens: &[u32],
        index_pos: usize,
        seq: SeqId,
        cache: &mut C,
    ) -> Result<(Tensor, ForwardInfo)> {
        let device = self.cos.device().clone();
        let n = tokens.len();
        let computed = cache.computed(seq)?;
        let first_write = computed.clamp(index_pos, index_pos + n) - index_pos;
        let x = Tensor::new(tokens, &device)?.unsqueeze(0)?;
        let mut x = self.wte.forward(&x)?;
        let mask = if n > 1 {
            Some(candle_transformers::utils::build_causal_mask(
                n, index_pos, &device,
            )?)
        } else {
            None
        };
        for (layer, block) in self.blocks.iter().enumerate() {
            let residual = &x;
            let h = block.rms_1.forward(&x)?;
            let h = self.attention(
                &block.attn,
                &h,
                index_pos,
                first_write,
                layer,
                seq,
                cache,
                mask.as_ref(),
            )?;
            let x1 = (h + residual)?;
            let h = block.rms_2.forward(&x1)?;
            let h = block
                .down
                .forward(&(silu(&block.gate.forward(&h)?)? * block.up.forward(&h)?)?)?;
            x = (h + &x1)?;
        }
        let x = self.ln_f.forward(&x)?;
        let logits = self.lm_head.forward(&x)?.to_dtype(DType::F32)?;
        Ok((
            logits,
            ForwardInfo {
                written: n - first_write,
                attended: index_pos + n,
            },
        ))
    }

    fn rope(&self, x: &Tensor, index_pos: usize) -> Result<Tensor> {
        // Identical to llama2_c's CausalSelfAttention::apply_rotary_emb.
        let (b_sz, seq_len, h, n_embd) = x.dims4()?;
        let cos = self.cos.i(index_pos..index_pos + seq_len)?.unsqueeze(1)?;
        let sin = self.sin.i(index_pos..index_pos + seq_len)?.unsqueeze(1)?;
        let cos = cos.broadcast_as((b_sz, seq_len, 1, n_embd / 2, 1))?;
        let sin = sin.broadcast_as((b_sz, seq_len, 1, n_embd / 2, 1))?;
        let x = x.reshape((b_sz, seq_len, h, n_embd / 2, 2))?;
        let x0 = x.narrow(D::Minus1, 0, 1)?;
        let x1 = x.narrow(D::Minus1, 1, 1)?;
        let dst0 = (x0.broadcast_mul(&cos)? - x1.broadcast_mul(&sin)?)?;
        let dst1 = (x0.broadcast_mul(&sin)? + x1.broadcast_mul(&cos)?)?;
        Tensor::cat(&[&dst0, &dst1], D::Minus1)?.reshape((b_sz, seq_len, h, n_embd))
    }

    #[allow(clippy::too_many_arguments)]
    fn attention<C: KvTensors>(
        &self,
        a: &Attention,
        x: &Tensor,
        index_pos: usize,
        first_write: usize,
        layer: usize,
        seq: SeqId,
        cache: &mut C,
        mask: Option<&Tensor>,
    ) -> Result<Tensor> {
        let (b_sz, n, n_embd) = x.dims3()?;
        let q = a.q_proj.forward(x)?.reshape((b_sz, n, a.n_head, a.head_dim))?;
        let k = a.k_proj.forward(x)?.reshape((b_sz, n, a.n_kv_head, a.head_dim))?;
        let v = a.v_proj.forward(x)?.reshape((b_sz, n, a.n_kv_head, a.head_dim))?;
        let q = self.rope(&q, index_pos)?;
        let k = self.rope(&k, index_pos)?;

        // Store the new positions' K/V in KVCacheX (token-major: [pos][kv_head][head_dim]).
        if first_write < n {
            let kw = k.narrow(1, first_write, n - first_write)?.contiguous()?;
            let vw = v.narrow(1, first_write, n - first_write)?.contiguous()?;
            cache.write(seq, index_pos + first_write, layer as u32, &kw, &vw)?;
        }
        // Paged attention straight from the block table, when the backend has it.
        if let Some(y) = cache.attend(seq, &q, index_pos, layer as u32)? {
            let y = y.reshape(&[b_sz, n, n_embd])?;
            return a.o_proj.forward(&y);
        }
        // Otherwise gather every position's K/V from the block table, in order.
        let total = index_pos + n;
        let (k, v) = cache.gather(seq, total, layer as u32, (a.n_kv_head, a.head_dim), x.device())?;
        debug_assert_eq!(b_sz, 1);

        // From here on: llama2_c's attention, unchanged.
        let k = repeat_kv(k, a.n_head / a.n_kv_head)?;
        let v = repeat_kv(v, a.n_head / a.n_kv_head)?;
        let q = q.transpose(1, 2)?.contiguous()?;
        let k = k.transpose(1, 2)?.contiguous()?;
        let v = v.transpose(1, 2)?.contiguous()?;
        let att = (q.matmul(&k.t()?)? / (a.head_dim as f64).sqrt())?;
        let att = match mask {
            Some(mask) => {
                let mask = mask.broadcast_as(att.shape())?;
                let neg = Tensor::new(f32::NEG_INFINITY, att.device())?.broadcast_as(mask.shape().dims())?;
                mask.where_cond(&neg, &att)?
            }
            None => att,
        };
        let att = candle_nn::ops::softmax(&att, D::Minus1)?;
        let y = att.matmul(&v.contiguous()?)?;
        let y = y.transpose(1, 2)?.reshape(&[b_sz, n, n_embd])?;
        a.o_proj.forward(&y)
    }
}

fn repeat_kv(x: Tensor, n_rep: usize) -> Result<Tensor> {
    if n_rep == 1 {
        return Ok(x);
    }
    let (b_sz, seq_len, n_kv_head, head_dim) = x.dims4()?;
    x.unsqueeze(3)?
        .expand((b_sz, seq_len, n_kv_head, n_rep, head_dim))?
        .reshape((b_sz, seq_len, n_kv_head * n_rep, head_dim))
}

/// The default device (CPU). GPU runs pass a CUDA device explicitly (feature `cuda`).
pub fn device() -> Device {
    Device::Cpu
}
