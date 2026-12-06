//! Two engines that run the same Candle llama2.c model on the same weights and differ only in
//! where K/V live:
//!
//! * [`NativeEngine`]: Candle's unmodified `llama2_c::Llama` with its native cache (one
//!   contiguous tensor per layer per sequence, grown with `Tensor::cat`);
//! * [`KvxEngine`]: [`PagedLlama`] with K/V in a KVCacheX [`PagedKvCache`] (paged blocks,
//!   optional exact prefix cache, copy-on-write forks).
//!
//! Each forward pass runs one sequence (batch size 1); concurrent sequences are interleaved by
//! the caller.

use std::collections::HashMap;

use candle_core::{Device, IndexOp, Result, Tensor};
use candle_nn::VarBuilder;
use candle_transformers::models::llama2_c::{Cache, Config, Llama};
use kvcachex::{
    CacheConfig, CacheStats, CpuKvStorage, KvStorage, PagedKvCache, QuantizedKvStorage, SeqId, StorageFormat,
};

use crate::model::{geometry, KvState, KvTensors, PagedLlama};

/// What admitting a prompt cost.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct Prefill {
    /// Prompt positions the model ran in the prefill forward pass.
    pub computed_tokens: usize,
    /// Prompt positions whose K/V came from the prefix cache (not recomputed).
    pub cached_tokens: usize,
}

pub trait Engine {
    fn label(&self) -> &'static str;
    /// Admits request `id` with `prompt` and runs prefill. Returns the logits of the last prompt
    /// position.
    fn prefill(&mut self, id: usize, prompt: &[u32]) -> Result<(Vec<f32>, Prefill)>;
    /// Appends `token` to request `id`, runs one decode step, returns the next-token logits.
    fn decode(&mut self, id: usize, token: u32) -> Result<Vec<f32>>;
    /// Creates request `child` as a copy of `parent` (same tokens and K/V so far).
    fn fork(&mut self, parent: usize, child: usize) -> Result<()>;
    /// Ends request `id` and frees (or, with prefix caching, caches) its K/V.
    fn finish(&mut self, id: usize) -> Result<()>;
    /// Bytes of K/V currently held for live requests.
    fn kv_bytes_in_use(&self) -> usize;
    /// Bytes of K/V memory allocated (KVCacheX preallocates its whole block pool).
    fn kv_bytes_allocated(&self) -> usize;
    /// The device the model runs on.
    fn device(&self) -> &Device;
}

fn last_logits(logits: &Tensor) -> Result<Vec<f32>> {
    let n = logits.dim(1)?;
    logits.i((0, n - 1))?.to_vec1::<f32>()
}

fn empty_prompt() -> candle_core::Error {
    candle_core::Error::Msg("empty prompt: prefill needs at least one token".into())
}

fn missing(id: usize) -> candle_core::Error {
    candle_core::Error::Msg(format!("unknown request {id}"))
}

fn kvx(e: kvcachex::CacheError) -> candle_core::Error {
    candle_core::Error::Msg(format!("kvcachex: {e}"))
}

/// Candle's model and native KV cache, unmodified.
#[derive(Debug)]
pub struct NativeEngine {
    model: Llama,
    template: Cache,
    seqs: HashMap<usize, (Cache, usize)>,
    device: Device,
}

impl NativeEngine {
    /// Runs on the device of `vb` (CPU, or CUDA with feature `cuda`).
    pub fn new(vb: VarBuilder, cfg: Config) -> Result<Self> {
        let device = vb.device().clone();
        let template = Cache::new(true, &cfg, vb.pp("rot"))?;
        Ok(Self {
            model: Llama::load(vb, cfg)?,
            template,
            seqs: HashMap::new(),
            device,
        })
    }
}

impl Engine for NativeEngine {
    fn label(&self) -> &'static str {
        "candle-native"
    }

    fn prefill(&mut self, id: usize, prompt: &[u32]) -> Result<(Vec<f32>, Prefill)> {
        if prompt.is_empty() {
            return Err(empty_prompt());
        }
        let mut cache = self.template.clone();
        let x = Tensor::new(prompt, &self.device)?.unsqueeze(0)?;
        let logits = self.model.forward(&x, 0, &mut cache)?;
        self.seqs.insert(id, (cache, prompt.len()));
        Ok((
            last_logits(&logits)?,
            Prefill {
                computed_tokens: prompt.len(),
                cached_tokens: 0,
            },
        ))
    }

    fn decode(&mut self, id: usize, token: u32) -> Result<Vec<f32>> {
        let (cache, pos) = self.seqs.get_mut(&id).ok_or_else(|| missing(id))?;
        let x = Tensor::new(&[token], &self.device)?.unsqueeze(0)?;
        let logits = self.model.forward(&x, *pos, cache)?;
        *pos += 1;
        last_logits(&logits)
    }

    fn fork(&mut self, parent: usize, child: usize) -> Result<()> {
        let entry = self.seqs.get(&parent).ok_or_else(|| missing(parent))?.clone();
        self.seqs.insert(child, entry);
        Ok(())
    }

    fn finish(&mut self, id: usize) -> Result<()> {
        self.seqs.remove(&id).map(|_| ()).ok_or_else(|| missing(id))
    }

    fn kv_bytes_in_use(&self) -> usize {
        // A fork shares the parent's tensors until its next step (Candle tensors are
        // reference-counted), so this slightly over-counts right after a fork.
        self.seqs
            .values()
            .flat_map(|(c, _)| c.kvs.iter().flatten())
            .map(|(k, v)| (k.elem_count() + v.elem_count()) * 4)
            .sum()
    }

    fn kv_bytes_allocated(&self) -> usize {
        self.kv_bytes_in_use()
    }

    fn device(&self) -> &Device {
        &self.device
    }
}

/// The same model with K/V managed by KVCacheX.
#[derive(Debug)]
pub struct KvxEngine<S: KvStorage = CpuKvStorage> {
    model: PagedLlama,
    pub(crate) kv: KvState<S>,
    seqs: HashMap<usize, SeqId>,
    prefix_caching: bool,
    device: Device,
}

impl KvxEngine<CpuKvStorage> {
    /// CPU reference engine: model and K/V in host memory.
    pub fn new(vb: VarBuilder, cfg: Config, kv: CacheConfig) -> Result<Self> {
        let cache = PagedKvCache::new_cpu(&geometry(&cfg), kv);
        Self::with_cache(vb, cfg, cache)
    }

    /// CPU engine storing K/V as `format` (`f32`, `f16` or `bf16`).
    pub fn with_format(vb: VarBuilder, cfg: Config, kv: CacheConfig, format: StorageFormat) -> Result<Self> {
        let cache = PagedKvCache::new_cpu_with_format(&geometry(&cfg), kv, format).map_err(kvx)?;
        Self::with_cache(vb, cfg, cache)
    }
}

impl KvxEngine<QuantizedKvStorage> {
    /// CPU engine storing K/V as int8 with `residual_blocks` full-precision residual blocks.
    pub fn quantized(vb: VarBuilder, cfg: Config, kv: CacheConfig, residual_blocks: u32) -> Result<Self> {
        let st = QuantizedKvStorage::new(&geometry(&cfg), kv.block_size, kv.num_blocks, residual_blocks)
            .map_err(|e| kvx(e.into()))?;
        let cache = PagedKvCache::with_storage(kv, st).map_err(kvx)?;
        Self::with_cache(vb, cfg, cache)
    }
}

impl<S: KvStorage> KvxEngine<S> {
    /// An engine over an existing cache; the model runs on the device of `vb`.
    pub fn with_cache(vb: VarBuilder, cfg: Config, cache: PagedKvCache<S>) -> Result<Self> {
        let device = vb.device().clone();
        let rope = Cache::new(true, &cfg, vb.pp("rot"))?;
        let prefix_caching = cache.manager().config().enable_prefix_caching;
        let kv = KvState::new(cache, cfg.n_layers, cfg.seq_len);
        Ok(Self {
            model: PagedLlama::load(vb, cfg, &rope)?,
            kv,
            seqs: HashMap::new(),
            prefix_caching,
            device,
        })
    }

    pub fn cache(&self) -> &PagedKvCache<S> {
        &self.kv.cache
    }

    pub fn cache_mut(&mut self) -> &mut PagedKvCache<S> {
        &mut self.kv.cache
    }

    /// Gather buffers allocated so far (the CUDA gather path reuses one per layer; paged attention
    /// and the CPU path use none).
    pub fn gather_buffer_allocations(&self) -> usize {
        self.kv.gather_allocations()
    }

    /// Whether attention reads K/V in place through the block table (CUDA default) instead of
    /// gathering them into a dense buffer.
    pub fn paged_attention(&self) -> bool {
        self.kv.paged_attention
    }

    /// Selects paged attention (`true`) or gather + dense attention (`false`). On CUDA this is
    /// the `kvx-paged-attention` kernel; on host storage, KVCacheX's CPU reference
    /// (`PagedKvCache::attend`).
    pub fn set_paged_attention(&mut self, on: bool) {
        self.kv.paged_attention = on;
    }

    pub fn stats(&self) -> CacheStats {
        self.kv.cache.manager().stats()
    }

    /// Bytes per block as actually stored (format-aware; a quantized pool's residual is
    /// spread over its blocks).
    fn block_bytes(&self) -> usize {
        let blocks = self.kv.cache.storage().layout().num_blocks.max(1);
        self.kv.cache.storage().storage_bytes() / blocks
    }
}

impl<S: KvStorage> Engine for KvxEngine<S>
where
    KvState<S>: KvTensors,
{
    fn label(&self) -> &'static str {
        if self.prefix_caching {
            "kvcachex-prefix"
        } else {
            "kvcachex"
        }
    }

    fn prefill(&mut self, id: usize, prompt: &[u32]) -> Result<(Vec<f32>, Prefill)> {
        // Regression (audit L1): `prompt.len() - 1` below underflowed for an empty prompt.
        if prompt.is_empty() {
            return Err(empty_prompt());
        }
        if self.seqs.contains_key(&id) {
            return Err(candle_core::Error::Msg(format!("request {id} already exists")));
        }
        let adm = self.kv.cache.create_sequence(0, prompt).map_err(kvx)?;
        // A fully cached prompt still needs logits for its last position: run that token
        // again; its K/V are read from the cache, not rewritten.
        let start = adm.cached_tokens.min(prompt.len() - 1);
        let done = self
            .model
            .forward(&prompt[start..], start, adm.seq, &mut self.kv)
            .and_then(|(logits, _)| {
                self.kv.cache.mark_computed(adm.seq, prompt.len()).map_err(kvx)?;
                last_logits(&logits)
            });
        let logits = match done {
            Ok(l) => l,
            Err(e) => {
                // Never leave a half-computed sequence behind: its blocks would stay pinned, and
                // nothing was published (publication happens only in `mark_computed`).
                let _ = self.kv.cache.release(adm.seq);
                return Err(e);
            }
        };
        self.seqs.insert(id, adm.seq);
        Ok((
            logits,
            Prefill {
                computed_tokens: prompt.len() - start,
                cached_tokens: adm.cached_tokens,
            },
        ))
    }

    /// A failed step ends the request: its sequence is released, because the reserved slot of
    /// `token` holds no valid K/V and a retry would attend over it.
    fn decode(&mut self, id: usize, token: u32) -> Result<Vec<f32>> {
        let seq = *self.seqs.get(&id).ok_or_else(|| missing(id))?;
        let pos = self.kv.cache.manager().len(seq).map_err(kvx)?;
        // `OutOfBlocks` changes nothing, so the request stays usable after it.
        self.kv.cache.append_tokens(seq, &[token]).map_err(kvx)?;
        let done = self
            .model
            .forward(&[token], pos, seq, &mut self.kv)
            .and_then(|(logits, _)| {
                self.kv.cache.mark_computed(seq, pos + 1).map_err(kvx)?;
                last_logits(&logits)
            });
        if done.is_err() {
            self.seqs.remove(&id);
            let _ = self.kv.cache.release(seq);
        }
        done
    }

    fn fork(&mut self, parent: usize, child: usize) -> Result<()> {
        let seq = *self.seqs.get(&parent).ok_or_else(|| missing(parent))?;
        let forked = self.kv.cache.fork(seq).map_err(kvx)?;
        self.seqs.insert(child, forked);
        Ok(())
    }

    fn finish(&mut self, id: usize) -> Result<()> {
        let seq = self.seqs.remove(&id).ok_or_else(|| missing(id))?;
        self.kv.cache.release(seq).map_err(kvx)
    }

    fn kv_bytes_in_use(&self) -> usize {
        self.stats().used_blocks as usize * self.block_bytes()
    }

    fn kv_bytes_allocated(&self) -> usize {
        self.stats().total_blocks as usize * self.block_bytes()
    }

    fn device(&self) -> &Device {
        &self.device
    }
}

/// Index of the largest logit (greedy decoding; ties go to the lowest index).
pub fn argmax(logits: &[f32]) -> u32 {
    let mut best = 0;
    for (i, &x) in logits.iter().enumerate() {
        if x > logits[best] {
            best = i;
        }
    }
    best as u32
}
