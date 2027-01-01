//! First-class GGUF quantized Llama/Mistral/Qwen2 engine backed by KVCacheX.
//!
//! Mirrors `candle_transformers::models::quantized_llama::ModelWeights` layer by layer (same
//! `QMatMul`, `RmsNorm`, RoPE convention, and GGUF metadata) while replacing Candle's growing
//! `Tensor::cat` KV cache with KVCacheX [`KvState`]:
//!
//! * **CPU**: `BlockOrder::Hnd` + zero-copy `attend_fast` / `attend_with_pool` (NEON/`fcvtl` or
//!   AVX2+FMA+F16C with `--features simd`) across all 7 formats (`f32`, `f16`, `bf16`, `fp8-e4m3`,
//!   `int8`, `int4`, `turbo-int4`).
//! * **CUDA** (`--features cuda`): `Algorithm::SplitK` + optional Tensor-Core Flash Prefill across
//!   `f32`, `f16`, and `int8` GPU KV pools.

use std::collections::HashMap;
use std::fs::File;
use std::path::Path;

use candle_core::quantized::{gguf_file, QMatMul};
use candle_core::{DType, Device, IndexOp, Result, Tensor};
use candle_nn::{Embedding, Module};
use candle_transformers::models::quantized_llama::{ModelWeights as NativeQuantizedLlama, MAX_SEQ_LEN};
use candle_transformers::quantized_nn::RmsNorm;
use kvcachex::geometry::ModelGeometry;
use kvcachex::{
    BlockOrder, CacheConfig, CacheStats, CpuKvStorage, KvStorage, PagedKvCache, SeqId, StorageFormat,
};

use crate::engine::{Engine, Prefill};
use crate::model::{kvx, KvState, KvTensors};

/// Architecture and tokenizer metadata extracted from a GGUF checkpoint.
#[derive(Debug, Clone)]
pub struct GgufMeta {
    pub architecture: String,
    pub num_layers: usize,
    pub num_heads: usize,
    pub num_kv_heads: usize,
    pub head_dim: usize,
    pub embedding_length: usize,
    pub rope_dim: usize,
    pub rope_freq_base: f32,
    pub rms_norm_eps: f64,
    pub rope_is_neox: bool,
    pub vocab_size: usize,
    pub bos_token_id: u32,
    pub eos_token_id: u32,
    pub max_seq_len: usize,
}

impl GgufMeta {
    /// Extracts model metadata from parsed GGUF header `ct`.
    pub fn from_content(ct: &gguf_file::Content) -> Result<Self> {
        let md_get = |s: &str| match ct.metadata.get(s) {
            None => candle_core::bail!("cannot find {s} in GGUF metadata"),
            Some(v) => Ok(v),
        };
        let arch = ct
            .metadata
            .get("general.architecture")
            .and_then(|v| v.to_string().ok())
            .cloned()
            .unwrap_or_else(|| "llama".to_string());
        let head_count = md_get("llama.attention.head_count")?.to_u32()? as usize;
        let head_count_kv = md_get("llama.attention.head_count_kv")?.to_u32()? as usize;
        let block_count = md_get("llama.block_count")?.to_u32()? as usize;
        let embedding_length = md_get("llama.embedding_length")?.to_u32()? as usize;
        let rope_dim = md_get("llama.rope.dimension_count")?.to_u32()? as usize;
        let rms_norm_eps = md_get("llama.attention.layer_norm_rms_epsilon")?.to_f32()? as f64;
        let rope_freq_base = md_get("llama.rope.freq_base")
            .and_then(|m| m.to_f32())
            .unwrap_or(10_000.0);
        let rope_is_neox = matches!(
            arch.as_str(),
            "qwen"
                | "qwen2"
                | "qwen2moe"
                | "qwen3"
                | "qwen3moe"
                | "falcon"
                | "grok"
                | "dbrx"
                | "phi2"
                | "phi3"
                | "phimoe"
                | "stablelm"
                | "starcoder2"
                | "bert"
                | "nomic-bert"
                | "jina-bert-v2"
                | "olmo2"
                | "olmoe"
                | "codeshell"
                | "plamo"
        );
        let vocab_size = ct
            .metadata
            .get("tokenizer.ggml.tokens")
            .and_then(|v| v.to_vec().ok())
            .map(|v| v.len())
            .unwrap_or(32_000);
        let bos_token_id = ct
            .metadata
            .get("tokenizer.ggml.bos_token_id")
            .and_then(|v| v.to_u32().ok())
            .unwrap_or(1);
        let eos_token_id = ct
            .metadata
            .get("tokenizer.ggml.eos_token_id")
            .and_then(|v| v.to_u32().ok())
            .unwrap_or(2);
        Ok(Self {
            architecture: arch,
            num_layers: block_count,
            num_heads: head_count,
            num_kv_heads: head_count_kv,
            head_dim: embedding_length / head_count,
            embedding_length,
            rope_dim,
            rope_freq_base,
            rms_norm_eps,
            rope_is_neox,
            vocab_size,
            bos_token_id,
            eos_token_id,
            max_seq_len: MAX_SEQ_LEN,
        })
    }

    /// KVCacheX [`ModelGeometry`] for this GGUF checkpoint.
    pub fn geometry(&self) -> ModelGeometry {
        ModelGeometry {
            name: self.architecture.clone(),
            num_layers: self.num_layers as u32,
            num_query_heads: self.num_heads as u32,
            num_kv_heads: self.num_kv_heads as u32,
            head_dim: self.head_dim as u32,
            dtype: kvcachex::DType::F32,
        }
    }
}

#[derive(Debug, Clone)]
struct Mlp {
    w1: QMatMul,
    w2: QMatMul,
    w3: QMatMul,
}

impl Module for Mlp {
    fn forward(&self, xs: &Tensor) -> Result<Tensor> {
        let w1 = self.w1.forward(xs)?;
        let w3 = self.w3.forward(xs)?;
        self.w2.forward(&(candle_nn::ops::silu(&w1)? * w3)?)
    }
}

#[derive(Debug, Clone)]
enum MlpOrMoe {
    Mlp(Mlp),
    MoE {
        n_expert_used: usize,
        gate_inp: QMatMul,
        experts: Vec<Mlp>,
    },
}

impl Module for MlpOrMoe {
    fn forward(&self, xs: &Tensor) -> Result<Tensor> {
        match self {
            Self::Mlp(mlp) => mlp.forward(xs),
            Self::MoE {
                n_expert_used,
                gate_inp,
                experts,
            } => {
                let (b_size, seq_len, hidden_dim) = xs.dims3()?;
                let xs = xs.reshape(((), hidden_dim))?;
                let router_logits = gate_inp.forward(&xs)?;
                let routing_weights = candle_nn::ops::softmax_last_dim(&router_logits)?;
                let routing_weights = routing_weights.to_dtype(DType::F32)?.to_vec2::<f32>()?;
                let mut top_x = vec![vec![]; experts.len()];
                let mut selected_rws = vec![vec![]; experts.len()];
                for (row_idx, rw) in routing_weights.iter().enumerate() {
                    let mut dst: Vec<u32> = (0..rw.len() as u32).collect();
                    dst.sort_by(|&i, &j| rw[j as usize].total_cmp(&rw[i as usize]));
                    let mut sum = 0f32;
                    for &eidx in dst.iter().take(*n_expert_used) {
                        let eidx = eidx as usize;
                        sum += rw[eidx];
                        top_x[eidx].push(row_idx as u32);
                    }
                    for &eidx in dst.iter().take(*n_expert_used) {
                        let eidx = eidx as usize;
                        selected_rws[eidx].push(rw[eidx] / sum);
                    }
                }
                let mut ys = xs.zeros_like()?;
                for (eidx, expert) in experts.iter().enumerate() {
                    let tx = &top_x[eidx];
                    if tx.is_empty() {
                        continue;
                    }
                    let tx = Tensor::new(tx.as_slice(), xs.device())?;
                    let rws = Tensor::new(selected_rws[eidx].as_slice(), xs.device())?.reshape(((), 1))?;
                    let cur = xs.index_select(&tx, 0)?.reshape(((), hidden_dim))?;
                    let h = expert.forward(&cur)?.broadcast_mul(&rws)?;
                    ys = ys.index_add(&tx, &h, 0)?;
                }
                ys.reshape((b_size, seq_len, hidden_dim))
            }
        }
    }
}

#[derive(Debug, Clone)]
struct Layer {
    wq: QMatMul,
    wk: QMatMul,
    wv: QMatMul,
    wo: QMatMul,
    attn_norm: RmsNorm,
    mlp_or_moe: MlpOrMoe,
    ffn_norm: RmsNorm,
    n_head: usize,
    n_kv_head: usize,
    head_dim: usize,
    rope_is_neox: bool,
    cos: Tensor,
    sin: Tensor,
    neg_inf: Tensor,
}

impl Layer {
    fn apply_rope(&self, x: &Tensor, index_pos: usize) -> Result<Tensor> {
        let (_b_sz, _n_head, seq_len, _hd) = x.dims4()?;
        let cos = self.cos.narrow(0, index_pos, seq_len)?;
        let sin = self.sin.narrow(0, index_pos, seq_len)?;
        let x = x.contiguous()?;
        if self.rope_is_neox {
            candle_nn::rotary_emb::rope(&x, &cos, &sin)
        } else {
            candle_nn::rotary_emb::rope_i(&x, &cos, &sin)
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn forward_attn<C: KvTensors>(
        &self,
        x: &Tensor,
        mask: Option<&Tensor>,
        index_pos: usize,
        first_write: usize,
        layer: u32,
        seq: SeqId,
        cache: &mut C,
    ) -> Result<Tensor> {
        let (b_sz, seq_len, n_embd) = x.dims3()?;
        let q = self.wq.forward(x)?;
        let k = self.wk.forward(x)?;
        let v = self.wv.forward(x)?;

        let q = q
            .reshape((b_sz, seq_len, self.n_head, self.head_dim))?
            .transpose(1, 2)?;
        let k = k
            .reshape((b_sz, seq_len, self.n_kv_head, self.head_dim))?
            .transpose(1, 2)?;
        let v = v
            .reshape((b_sz, seq_len, self.n_kv_head, self.head_dim))?
            .transpose(1, 2)?
            .contiguous()?;

        let q = self.apply_rope(&q, index_pos)?;
        let k = self.apply_rope(&k, index_pos)?;

        if first_write < seq_len {
            let k_nhd = k.transpose(1, 2)?;
            let v_nhd = v.transpose(1, 2)?;
            let kw = k_nhd
                .narrow(1, first_write, seq_len - first_write)?
                .contiguous()?;
            let vw = v_nhd
                .narrow(1, first_write, seq_len - first_write)?
                .contiguous()?;
            cache.write(seq, index_pos + first_write, layer, &kw, &vw)?;
        }

        let q_nhd = q.transpose(1, 2)?.contiguous()?;
        if let Some(y_nhd) = cache.attend(seq, &q_nhd, index_pos, layer)? {
            let y = y_nhd.reshape((b_sz, seq_len, n_embd))?;
            return self.wo.forward(&y);
        }

        // Fallback dense gather path (only when `--attention gather` is explicitly requested).
        let total = index_pos + seq_len;
        let (kg, vg) = cache.gather(seq, total, layer, (self.n_kv_head, self.head_dim), x.device())?;
        let kg = kg.transpose(1, 2)?;
        let vg = vg.transpose(1, 2)?;
        let k = candle_transformers::utils::repeat_kv(kg, self.n_head / self.n_kv_head)?;
        let v = candle_transformers::utils::repeat_kv(vg, self.n_head / self.n_kv_head)?;
        let att = (q.matmul(&k.t()?)? / (self.head_dim as f64).sqrt())?;
        let att = match mask {
            None => att,
            Some(m) => {
                let m = m.broadcast_as(att.shape())?;
                m.where_cond(&self.neg_inf.broadcast_as(att.shape())?, &att)?
            }
        };
        let att = candle_nn::ops::softmax_last_dim(&att)?;
        let y = att.matmul(&v.contiguous()?)?;
        let y = y.transpose(1, 2)?.reshape((b_sz, seq_len, n_embd))?;
        self.wo.forward(&y)
    }
}

fn precompute_freqs_cis(head_dim: usize, freq_base: f32, device: &Device) -> Result<(Tensor, Tensor)> {
    let theta: Vec<f32> = (0..head_dim)
        .step_by(2)
        .map(|i| 1f32 / freq_base.powf(i as f32 / head_dim as f32))
        .collect();
    let theta = Tensor::new(theta.as_slice(), device)?;
    let idx_theta = Tensor::arange(0, MAX_SEQ_LEN as u32, device)?
        .to_dtype(DType::F32)?
        .reshape((MAX_SEQ_LEN, 1))?
        .matmul(&theta.reshape((1, theta.elem_count()))?)?;
    Ok((idx_theta.cos()?, idx_theta.sin()?))
}

/// Quantized GGUF Llama/Mistral/Qwen2 model reading & writing K/V through KVCacheX [`KvTensors`].
#[derive(Debug, Clone)]
pub struct PagedQuantizedLlama {
    tok_embeddings: Embedding,
    layers: Vec<Layer>,
    norm: RmsNorm,
    output: QMatMul,
    masks: HashMap<(usize, usize), Tensor>,
    pub meta: GgufMeta,
    device: Device,
}

impl PagedQuantizedLlama {
    /// Loads a quantized GGUF checkpoint onto `device`.
    pub fn from_gguf_path(path: &Path, device: &Device) -> Result<Self> {
        let mut file = File::open(path)?;
        let ct = gguf_file::Content::read(&mut file)?;
        Self::from_gguf(ct, &mut file, device)
    }

    /// Loads from a pre-parsed GGUF header and reader.
    pub fn from_gguf<R: std::io::Seek + std::io::Read>(
        ct: gguf_file::Content,
        reader: &mut R,
        device: &Device,
    ) -> Result<Self> {
        let meta = GgufMeta::from_content(&ct)?;
        let n_expert = ct
            .metadata
            .get("llama.expert_count")
            .and_then(|v| v.to_u32().ok())
            .unwrap_or(0) as usize;
        let n_expert_used = ct
            .metadata
            .get("llama.expert_used_count")
            .and_then(|v| v.to_u32().ok())
            .unwrap_or(0) as usize;

        let (cos, sin) = precompute_freqs_cis(meta.rope_dim, meta.rope_freq_base, device)?;
        let neg_inf = Tensor::new(f32::NEG_INFINITY, device)?;

        let tok_embeddings_q = ct.tensor(reader, "token_embd.weight", device)?;
        let tok_embeddings = tok_embeddings_q.dequantize(device)?;
        let norm = RmsNorm::from_qtensor(
            ct.tensor(reader, "output_norm.weight", device)?,
            meta.rms_norm_eps,
        )?;
        let output = match ct.tensor(reader, "output.weight", device) {
            Ok(t) => t,
            Err(_) => tok_embeddings_q,
        };

        let mut layers = Vec::with_capacity(meta.num_layers);
        for layer_idx in 0..meta.num_layers {
            let prefix = format!("blk.{layer_idx}");
            let wq = ct.tensor(reader, &format!("{prefix}.attn_q.weight"), device)?;
            let wk = ct.tensor(reader, &format!("{prefix}.attn_k.weight"), device)?;
            let wv = ct.tensor(reader, &format!("{prefix}.attn_v.weight"), device)?;
            let wo = ct.tensor(reader, &format!("{prefix}.attn_output.weight"), device)?;
            let mlp_or_moe = if n_expert <= 1 {
                let w1 = ct.tensor(reader, &format!("{prefix}.ffn_gate.weight"), device)?;
                let w2 = ct.tensor(reader, &format!("{prefix}.ffn_down.weight"), device)?;
                let w3 = ct.tensor(reader, &format!("{prefix}.ffn_up.weight"), device)?;
                MlpOrMoe::Mlp(Mlp {
                    w1: QMatMul::from_qtensor(w1)?,
                    w2: QMatMul::from_qtensor(w2)?,
                    w3: QMatMul::from_qtensor(w3)?,
                })
            } else {
                let gate_inp = ct.tensor(reader, &format!("{prefix}.ffn_gate_inp.weight"), device)?;
                let mut experts = Vec::with_capacity(n_expert);
                for i in 0..n_expert {
                    let w1 = ct.tensor(reader, &format!("{prefix}.ffn_gate.{i}.weight"), device)?;
                    let w2 = ct.tensor(reader, &format!("{prefix}.ffn_down.{i}.weight"), device)?;
                    let w3 = ct.tensor(reader, &format!("{prefix}.ffn_up.{i}.weight"), device)?;
                    experts.push(Mlp {
                        w1: QMatMul::from_qtensor(w1)?,
                        w2: QMatMul::from_qtensor(w2)?,
                        w3: QMatMul::from_qtensor(w3)?,
                    });
                }
                MlpOrMoe::MoE {
                    n_expert_used,
                    gate_inp: QMatMul::from_qtensor(gate_inp)?,
                    experts,
                }
            };
            let attn_norm = ct.tensor(reader, &format!("{prefix}.attn_norm.weight"), device)?;
            let ffn_norm = ct.tensor(reader, &format!("{prefix}.ffn_norm.weight"), device)?;
            layers.push(Layer {
                wq: QMatMul::from_qtensor(wq)?,
                wk: QMatMul::from_qtensor(wk)?,
                wv: QMatMul::from_qtensor(wv)?,
                wo: QMatMul::from_qtensor(wo)?,
                attn_norm: RmsNorm::from_qtensor(attn_norm, meta.rms_norm_eps)?,
                mlp_or_moe,
                ffn_norm: RmsNorm::from_qtensor(ffn_norm, meta.rms_norm_eps)?,
                n_head: meta.num_heads,
                n_kv_head: meta.num_kv_heads,
                head_dim: meta.head_dim,
                rope_is_neox: meta.rope_is_neox,
                cos: cos.clone(),
                sin: sin.clone(),
                neg_inf: neg_inf.clone(),
            });
        }
        Ok(Self {
            tok_embeddings: Embedding::new(tok_embeddings, meta.embedding_length),
            layers,
            norm,
            output: QMatMul::from_qtensor(output)?,
            masks: HashMap::new(),
            meta,
            device: device.clone(),
        })
    }

    fn mask(&mut self, seq_len: usize, index_pos: usize) -> Result<Tensor> {
        let kv_len = index_pos + seq_len;
        if let Some(m) = self.masks.get(&(seq_len, kv_len)) {
            Ok(m.clone())
        } else {
            let m = candle_transformers::utils::build_causal_mask(seq_len, index_pos, &self.device)?;
            self.masks.insert((seq_len, kv_len), m.clone());
            Ok(m)
        }
    }

    /// Runs `tokens` at `index_pos..index_pos + seq_len` and returns last-position logits `(1, vocab)`.
    pub fn forward<C: KvTensors>(
        &mut self,
        tokens: &[u32],
        index_pos: usize,
        seq: SeqId,
        cache: &mut C,
    ) -> Result<Tensor> {
        let seq_len = tokens.len();
        let computed = cache.computed(seq)?;
        let first_write = computed.clamp(index_pos, index_pos + seq_len) - index_pos;
        let x = Tensor::new(tokens, &self.device)?.unsqueeze(0)?;
        let mask = if seq_len == 1 {
            None
        } else {
            Some(self.mask(seq_len, index_pos)?)
        };
        let mut layer_in = self.tok_embeddings.forward(&x)?;
        for (layer_idx, layer) in self.layers.iter().enumerate() {
            let x = layer_in;
            let residual = &x;
            let h = layer.attn_norm.forward(&x)?;
            let attn = layer.forward_attn(
                &h,
                mask.as_ref(),
                index_pos,
                first_write,
                layer_idx as u32,
                seq,
                cache,
            )?;
            let x = (attn + residual)?;
            let residual = &x;
            let h = layer.ffn_norm.forward(&x)?;
            let h = layer.mlp_or_moe.forward(&h)?;
            layer_in = (h + residual)?;
        }
        let x = self.norm.forward(&layer_in)?;
        let x = x.i((.., seq_len - 1, ..))?;
        self.output.forward(&x)?.to_dtype(DType::F32)
    }
}

/// Complete GGUF inference engine backed by KVCacheX (`PagedQuantizedLlama` + `KvState<S>`).
#[derive(Debug)]
pub struct PagedGgufEngine<S: KvStorage = CpuKvStorage> {
    model: PagedQuantizedLlama,
    pub kv: KvState<S>,
    seqs: HashMap<usize, SeqId>,
    prefix_caching: bool,
    device: Device,
}

impl PagedGgufEngine<CpuKvStorage> {
    /// Loads a GGUF checkpoint on CPU with `BlockOrder::Hnd` storage and optional `AttendPool`.
    pub fn new_cpu(
        path: &Path,
        kv: CacheConfig,
        format: StorageFormat,
        paged: bool,
        attend_threads: usize,
    ) -> Result<Self> {
        let model = PagedQuantizedLlama::from_gguf_path(path, &Device::Cpu)?;
        let geom = model.meta.geometry();
        let cache = PagedKvCache::new_cpu_with_options(&geom, kv, format, BlockOrder::Hnd).map_err(kvx)?;
        let mut state = KvState::new(cache, model.meta.num_layers, model.meta.max_seq_len);
        state.paged_attention = paged;
        state.set_attend_threads(attend_threads);
        Ok(Self {
            prefix_caching: kv.enable_prefix_caching,
            model,
            kv: state,
            seqs: HashMap::new(),
            device: Device::Cpu,
        })
    }
}

#[cfg(feature = "cuda")]
impl PagedGgufEngine<kvcachex::CudaKvStorage> {
    /// Loads a GGUF checkpoint on CUDA with Split-K paged attention (`f32`, `f16`, or `int8` KV)
    /// and optional Tensor-Core Flash Prefill.
    pub fn new_cuda(
        path: &Path,
        device: &Device,
        kv: CacheConfig,
        format: StorageFormat,
        paged: bool,
        flash_prefill: bool,
    ) -> Result<Self> {
        let model = PagedQuantizedLlama::from_gguf_path(path, device)?;
        let geom = model.meta.geometry();
        let mut state = crate::cuda::new_cuda_kv_state(device, &geom, kv, format, flash_prefill)?;
        state.paged_attention = paged;
        Ok(Self {
            prefix_caching: kv.enable_prefix_caching,
            model,
            kv: state,
            seqs: HashMap::new(),
            device: device.clone(),
        })
    }
}

impl<S: KvStorage> PagedGgufEngine<S> {
    pub fn meta(&self) -> &GgufMeta {
        &self.model.meta
    }

    pub fn stats(&self) -> CacheStats {
        self.kv.cache.manager().stats()
    }

    fn block_bytes(&self) -> usize {
        let blocks = self.kv.cache.storage().layout().num_blocks.max(1);
        self.kv.cache.storage().storage_bytes() / blocks
    }
}

impl<S: KvStorage> Engine for PagedGgufEngine<S>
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
        if prompt.is_empty() {
            candle_core::bail!("empty prompt");
        }
        let adm = self.kv.cache.create_sequence(0, prompt).map_err(kvx)?;
        let start = adm.cached_tokens.min(prompt.len() - 1);
        let res = self
            .model
            .forward(&prompt[start..], start, adm.seq, &mut self.kv)
            .and_then(|logits| {
                self.kv.cache.mark_computed(adm.seq, prompt.len()).map_err(kvx)?;
                logits.squeeze(0)?.to_vec1::<f32>()
            });
        let logits = match res {
            Ok(l) => l,
            Err(e) => {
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

    fn decode(&mut self, id: usize, token: u32) -> Result<Vec<f32>> {
        let seq = *self
            .seqs
            .get(&id)
            .ok_or_else(|| candle_core::Error::Msg(format!("unknown request {id}")))?;
        let pos = self.kv.cache.manager().len(seq).map_err(kvx)?;
        self.kv.cache.append_tokens(seq, &[token]).map_err(kvx)?;
        let res = self
            .model
            .forward(&[token], pos, seq, &mut self.kv)
            .and_then(|logits| {
                self.kv.cache.mark_computed(seq, pos + 1).map_err(kvx)?;
                logits.squeeze(0)?.to_vec1::<f32>()
            });
        if res.is_err() {
            self.seqs.remove(&id);
            let _ = self.kv.cache.release(seq);
        }
        res
    }

    fn fork(&mut self, parent: usize, child: usize) -> Result<()> {
        let seq = *self
            .seqs
            .get(&parent)
            .ok_or_else(|| candle_core::Error::Msg(format!("unknown request {parent}")))?;
        let forked = self.kv.cache.fork(seq).map_err(kvx)?;
        self.seqs.insert(child, forked);
        Ok(())
    }

    fn finish(&mut self, id: usize) -> Result<()> {
        let seq = self
            .seqs
            .remove(&id)
            .ok_or_else(|| candle_core::Error::Msg(format!("unknown request {id}")))?;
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

/// Unmodified Candle `quantized_llama::ModelWeights` wrapper for 1:1 matched GGUF benchmarks.
#[derive(Debug)]
pub struct NativeGgufEngine {
    model: NativeQuantizedLlama,
    pos: usize,
    device: Device,
    pub meta: GgufMeta,
}

impl NativeGgufEngine {
    pub fn load(path: &Path, device: &Device) -> Result<Self> {
        let mut file = File::open(path)?;
        let ct = gguf_file::Content::read(&mut file)?;
        let meta = GgufMeta::from_content(&ct)?;
        let model = NativeQuantizedLlama::from_gguf(ct, &mut file, device)?;
        Ok(Self {
            model,
            pos: 0,
            device: device.clone(),
            meta,
        })
    }

    pub fn clear(&mut self) {
        self.model.clear_kv_cache();
        self.pos = 0;
    }

    pub fn prefill(&mut self, prompt: &[u32]) -> Result<Vec<f32>> {
        self.clear();
        let x = Tensor::new(prompt, &self.device)?.unsqueeze(0)?;
        let logits = self.model.forward(&x, 0)?.to_dtype(DType::F32)?;
        self.pos = prompt.len();
        logits.squeeze(0)?.to_vec1::<f32>()
    }

    pub fn decode(&mut self, token: u32) -> Result<Vec<f32>> {
        let x = Tensor::new(&[token], &self.device)?.unsqueeze(0)?;
        let logits = self.model.forward(&x, self.pos)?.to_dtype(DType::F32)?;
        self.pos += 1;
        logits.squeeze(0)?.to_vec1::<f32>()
    }
}
