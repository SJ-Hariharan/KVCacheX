//! KV-cache memory geometry: how many bytes a token, a block, and a workload need.
//!
//! For every transformer layer, attention keeps one Key and one Value vector per KV head
//! per token. The per-token footprint is therefore
//!
//! ```text
//! bytes_per_token = 2 (K and V) * num_layers * num_kv_heads * head_dim * bytes_per_element
//! ```
//!
//! * **MHA** (multi-head attention): `num_kv_heads == num_query_heads`.
//! * **GQA** (grouped-query attention, Ainslie et al. 2023): `1 < num_kv_heads < num_query_heads`.
//! * **MQA** (multi-query attention, Shazeer 2019): `num_kv_heads == 1`.
//! * **MLA** (multi-head latent attention, DeepSeek-V2/V3): stores a single compressed latent
//!   vector `kv_lora_rank + qk_rope_head_dim` per token per layer instead of separate K/V heads.
//! * **Hybrid sliding-window**: interleaves local sliding-window layers (capped at `window`
//!   tokens) with full global-attention layers.

use std::fmt;

/// Element type of K/V values **for memory estimates**.
///
/// This only sizes estimates (`kvx estimate`, the simulator's byte budget); it does not choose
/// how a pool stores values; that is [`crate::StorageFormat`], whose int8/int4 formats also
/// store one `f32` scale per head vector ([`crate::KvStorage::storage_bytes`] counts it).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum DType {
    /// 32-bit floating-point element, four bytes.
    F32,
    /// 16-bit floating-point element, two bytes.
    F16,
    /// 16-bit brain floating-point element, two bytes.
    BF16,
    /// 8-bit float KV (e.g. E4M3); one byte per element.
    Fp8,
    /// 8-bit integer KV quantization; quantization scales are not counted.
    Int8,
    /// 4-bit integer KV quantization (0.5 bytes/element); scales are not counted.
    Int4,
}

impl DType {
    /// Element width in bits.
    pub const fn bits(self) -> u64 {
        match self {
            DType::F32 => 32,
            DType::F16 | DType::BF16 => 16,
            DType::Fp8 | DType::Int8 => 8,
            DType::Int4 => 4,
        }
    }

    /// Element width in whole bytes (rounded up for `Int4`; prefer [`Self::bits`] for exact sizing).
    pub const fn bytes(self) -> u64 {
        self.bits().div_ceil(8)
    }

    /// Parses a supported dtype spelling, returning `None` for unknown names.
    pub fn parse(s: &str) -> Option<Self> {
        match s.to_ascii_lowercase().as_str() {
            "f32" | "fp32" | "float32" => Some(DType::F32),
            "f16" | "fp16" | "float16" | "half" => Some(DType::F16),
            "bf16" | "bfloat16" => Some(DType::BF16),
            "fp8" | "f8" | "e4m3" | "fp8-e4m3" => Some(DType::Fp8),
            "int8" | "i8" => Some(DType::Int8),
            "int4" | "i4" | "q4" => Some(DType::Int4),
            _ => None,
        }
    }
}

impl fmt::Display for DType {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let s = match self {
            DType::F32 => "f32",
            DType::F16 => "f16",
            DType::BF16 => "bf16",
            DType::Fp8 => "fp8",
            DType::Int8 => "int8",
            DType::Int4 => "int4",
        };
        f.write_str(s)
    }
}

/// Attention layout class, derived from head counts.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AttentionKind {
    /// One key/value head per query head.
    Mha,
    /// Grouped-query attention, with this many query heads per key/value head.
    Gqa {
        /// Query heads sharing each KV head.
        group_size: u32,
    },
    /// One key/value head shared by multiple query heads.
    Mqa,
}

/// Per-layer attention type for heterogeneous / hybrid modern architectures.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub enum LayerAttention {
    /// Full causal attention storing K and V for every token.
    Full,
    /// Local sliding-window attention (optionally keeping `sink_tokens` attention sinks).
    SlidingWindow {
        /// Window size in tokens.
        window: u32,
        /// Initial sink tokens retained outside the window.
        sink_tokens: u32,
    },
    /// Multi-head latent attention (DeepSeek-V2/V3): one compressed vector per token.
    Mla {
        /// Low-rank KV latent dimension.
        kv_lora_rank: u32,
        /// Decoupled RoPE key dimension.
        qk_rope_head_dim: u32,
    },
}

/// Heterogeneous model geometry describing hybrid sliding-window / global and MLA models.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct HybridModelGeometry {
    /// Human-readable model name.
    pub name: String,
    /// Query attention head count.
    pub num_query_heads: u32,
    /// Stored key/value head count for full/SWA layers.
    pub num_kv_heads: u32,
    /// Head dimension for full/SWA layers.
    pub head_dim: u32,
    /// Element dtype for byte estimates.
    pub dtype: DType,
    /// Attention configuration of each transformer layer.
    pub layers: Vec<LayerAttention>,
}

impl HybridModelGeometry {
    /// Total KV bytes required by one sequence of `seq_len` tokens.
    pub fn total_bytes_at_seq_len(&self, seq_len: u64) -> u64 {
        let bits = self.dtype.bits();
        let full_per_tok_bits = 2 * self.num_kv_heads as u64 * self.head_dim as u64 * bits;
        let mut total_bits = 0u64;
        for layer in &self.layers {
            total_bits += match *layer {
                LayerAttention::Full => seq_len * full_per_tok_bits,
                LayerAttention::SlidingWindow { window, sink_tokens } => {
                    let cap = (window as u64).saturating_add(sink_tokens as u64);
                    seq_len.min(cap) * full_per_tok_bits
                }
                LayerAttention::Mla {
                    kv_lora_rank,
                    qk_rope_head_dim,
                } => {
                    let latent = kv_lora_rank as u64 + qk_rope_head_dim as u64;
                    seq_len * latent * bits
                }
            };
        }
        total_bits.div_ceil(8)
    }

    /// Average KV bytes per token for a sequence of `seq_len` tokens.
    pub fn bytes_per_token_at_seq_len(&self, seq_len: u64) -> f64 {
        if seq_len == 0 {
            0.0
        } else {
            self.total_bytes_at_seq_len(seq_len) as f64 / seq_len as f64
        }
    }

    /// Baseline KV bytes if every layer stored full un-compressed K and V for all `seq_len` tokens.
    pub fn full_baseline_bytes_at_seq_len(&self, seq_len: u64) -> u64 {
        let bits = 2
            * self.layers.len() as u64
            * self.num_kv_heads as u64
            * self.head_dim as u64
            * self.dtype.bits();
        (seq_len * bits).div_ceil(8)
    }

    /// Fraction of memory saved relative to standard full-attention layers (`0.0..1.0`).
    pub fn savings_vs_full(&self, seq_len: u64) -> f64 {
        let base = self.full_baseline_bytes_at_seq_len(seq_len);
        if base == 0 {
            0.0
        } else {
            1.0 - self.total_bytes_at_seq_len(seq_len) as f64 / base as f64
        }
    }

    /// Built-in hybrid and MLA presets.
    pub fn preset(name: &str) -> Option<Self> {
        Some(match name {
            "gemma-3-27b" => {
                // 62 layers, 5:1 local sliding window (1024) : global full attention.
                let layers = (0..62)
                    .map(|i| {
                        if (i + 1) % 6 == 0 {
                            LayerAttention::Full
                        } else {
                            LayerAttention::SlidingWindow {
                                window: 1024,
                                sink_tokens: 0,
                            }
                        }
                    })
                    .collect();
                HybridModelGeometry {
                    name: "gemma-3-27b".into(),
                    num_query_heads: 32,
                    num_kv_heads: 16,
                    head_dim: 128,
                    dtype: DType::F16,
                    layers,
                }
            }
            "llama-4-scout" => {
                // 48 layers, 3:1 interleaved local (8192) : global full attention.
                let layers = (0..48)
                    .map(|i| {
                        if (i + 1) % 4 == 0 {
                            LayerAttention::Full
                        } else {
                            LayerAttention::SlidingWindow {
                                window: 8192,
                                sink_tokens: 0,
                            }
                        }
                    })
                    .collect();
                HybridModelGeometry {
                    name: "llama-4-scout".into(),
                    num_query_heads: 40,
                    num_kv_heads: 8,
                    head_dim: 128,
                    dtype: DType::F16,
                    layers,
                }
            }
            "deepseek-v3" => {
                // 61 MLA layers: latent kv_lora_rank=512 + qk_rope_head_dim=64 (576 floats/tok/layer).
                let layers = vec![
                    LayerAttention::Mla {
                        kv_lora_rank: 512,
                        qk_rope_head_dim: 64,
                    };
                    61
                ];
                HybridModelGeometry {
                    name: "deepseek-v3".into(),
                    num_query_heads: 128,
                    num_kv_heads: 128,
                    head_dim: 128,
                    dtype: DType::F16,
                    layers,
                }
            }
            _ => return None,
        })
    }

    /// Names accepted by [`Self::preset`].
    pub const PRESETS: &'static [&'static str] = &["gemma-3-27b", "llama-4-scout", "deepseek-v3"];
}

/// The model dimensions that determine KV-cache size.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct ModelGeometry {
    /// Human-readable model or geometry name.
    pub name: String,
    /// Transformer layer count.
    pub num_layers: u32,
    /// Query attention head count.
    pub num_query_heads: u32,
    /// Stored key/value head count.
    pub num_kv_heads: u32,
    /// Elements in each head vector.
    pub head_dim: u32,
    /// Element type used for byte estimates.
    pub dtype: DType,
}

impl ModelGeometry {
    /// Checks that the dimensions are non-zero and that query heads divide evenly into KV groups.
    pub fn validate(&self) -> Result<(), String> {
        if self.num_layers == 0 || self.num_kv_heads == 0 || self.head_dim == 0 {
            return Err("num_layers, num_kv_heads and head_dim must be > 0".into());
        }
        if self.num_query_heads < self.num_kv_heads || !self.num_query_heads.is_multiple_of(self.num_kv_heads)
        {
            return Err(format!(
                "num_query_heads ({}) must be a positive multiple of num_kv_heads ({})",
                self.num_query_heads, self.num_kv_heads
            ));
        }
        Ok(())
    }

    /// Classifies the head layout as MHA, GQA or MQA.
    pub fn attention_kind(&self) -> AttentionKind {
        if self.num_kv_heads == 1 && self.num_query_heads > 1 {
            AttentionKind::Mqa
        } else if self.num_kv_heads == self.num_query_heads {
            AttentionKind::Mha
        } else {
            AttentionKind::Gqa {
                group_size: self.num_query_heads / self.num_kv_heads,
            }
        }
    }

    /// Number of f-elements of K (or V) for one token in one layer.
    pub const fn kv_elems_per_token_per_layer(&self) -> u64 {
        self.num_kv_heads as u64 * self.head_dim as u64
    }

    /// Bytes of K+V for one token across all layers (exact for 4-bit `Int4` as well).
    pub const fn bytes_per_token(&self) -> u64 {
        let bits = 2 * self.num_layers as u64 * self.kv_elems_per_token_per_layer() * self.dtype.bits();
        bits.div_ceil(8)
    }

    /// Bytes of K+V for one block of `block_size` token slots.
    pub const fn bytes_per_block(&self, block_size: u32) -> u64 {
        self.bytes_per_token() * block_size as u64
    }

    /// How many blocks fit in `budget_bytes` (floor).
    pub const fn blocks_for_budget(&self, budget_bytes: u64, block_size: u32) -> u64 {
        budget_bytes / self.bytes_per_block(block_size)
    }

    /// Well-known public configurations, from the models' published `config.json` files.
    pub fn preset(name: &str) -> Option<Self> {
        let g = |name: &str, l, q, kv, d| ModelGeometry {
            name: name.to_string(),
            num_layers: l,
            num_query_heads: q,
            num_kv_heads: kv,
            head_dim: d,
            dtype: DType::F16,
        };
        Some(match name {
            // MHA: 32 layers, 32 heads, hidden 4096.
            "llama-2-7b" => g("llama-2-7b", 32, 32, 32, 128),
            // GQA: 32 layers, 32 query heads, 8 KV heads.
            "llama-3-8b" => g("llama-3-8b", 32, 32, 8, 128),
            // GQA: 80 layers, 64 query heads, 8 KV heads.
            "llama-3-70b" => g("llama-3-70b", 80, 64, 8, 128),
            // GQA: 32 layers, 32 query heads, 8 KV heads.
            "mistral-7b" => g("mistral-7b", 32, 32, 8, 128),
            // MQA: 32 layers, 71 query heads, 1 KV head, head_dim 64.
            "falcon-7b" => g("falcon-7b", 32, 71, 1, 64),
            // Qwen2.5 GQA presets.
            "qwen2.5-7b" => g("qwen2.5-7b", 28, 28, 4, 128),
            "qwen2.5-72b" => g("qwen2.5-72b", 80, 64, 8, 128),
            // Gemma-3-27B nominal full-KV geometry (see HybridModelGeometry for 5:1 SWA savings).
            "gemma-3-27b" => g("gemma-3-27b", 62, 32, 16, 128),
            // DeepSeek-V3 MLA: 61 layers, compressed 576-dim latent vector (512 + 64 RoPE).
            "deepseek-v3-mla" => g("deepseek-v3-mla", 61, 128, 1, 576),
            // Tiny configuration for tests and CPU storage demos.
            "tiny" => g("tiny", 2, 4, 2, 8),
            _ => return None,
        })
    }

    /// Names accepted by [`Self::preset`].
    pub const PRESETS: &'static [&'static str] = &[
        "llama-2-7b",
        "llama-3-8b",
        "llama-3-70b",
        "mistral-7b",
        "falcon-7b",
        "qwen2.5-7b",
        "qwen2.5-72b",
        "gemma-3-27b",
        "deepseek-v3-mla",
        "tiny",
    ];
}

/// Result of estimating KV memory for a batch of sequences.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct MemoryEstimate {
    /// Sum of requested sequence lengths, in tokens.
    pub total_tokens: u64,
    /// Bytes if each sequence were stored exactly, with no block rounding.
    pub exact_bytes: u64,
    /// Bytes when each sequence is rounded up to whole blocks (paged allocation).
    pub paged_bytes: u64,
    /// Sum of rounded-up per-sequence block counts.
    pub blocks: u64,
    /// Bytes reserved if each sequence is allocated `reserve_len` tokens up front.
    pub reserved_bytes: u64,
    /// Bookkeeping estimate: block table entries (8 B each) plus per-block metadata.
    pub metadata_bytes: u64,
}

impl MemoryEstimate {
    /// Fraction of paged memory that holds no token (last-block slack).
    pub fn paged_internal_fragmentation(&self) -> f64 {
        if self.paged_bytes == 0 {
            0.0
        } else {
            1.0 - self.exact_bytes as f64 / self.paged_bytes as f64
        }
    }

    /// Fraction of reserved memory that holds no token.
    pub fn reservation_waste(&self) -> f64 {
        if self.reserved_bytes == 0 {
            0.0
        } else {
            1.0 - self.exact_bytes as f64 / self.reserved_bytes as f64
        }
    }
}

/// Size in bytes of the per-block metadata kept by [`crate::BlockPool`]. Approximate;
/// counts fields, not allocator overhead.
pub const BLOCK_METADATA_BYTES: u64 = 64;

/// Estimates memory for sequences of the given lengths.
///
/// `reserve_len` models a contiguous allocator that reserves the maximum length per
/// sequence (each sequence reserves `max(len, reserve_len)` tokens).
pub fn estimate(geom: &ModelGeometry, block_size: u32, seq_lens: &[u64], reserve_len: u64) -> MemoryEstimate {
    assert!(block_size > 0, "block_size must be > 0");
    let bpt = geom.bytes_per_token();
    let bs = block_size as u64;
    let total_tokens: u64 = seq_lens.iter().sum();
    let blocks: u64 = seq_lens.iter().map(|&l| l.div_ceil(bs)).sum();
    let reserved_tokens: u64 = seq_lens.iter().map(|&l| l.max(reserve_len)).sum();
    MemoryEstimate {
        total_tokens,
        exact_bytes: total_tokens * bpt,
        paged_bytes: blocks * bs * bpt,
        blocks,
        reserved_bytes: reserved_tokens * bpt,
        metadata_bytes: blocks * (8 + BLOCK_METADATA_BYTES),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn llama2_7b_is_512_kib_per_token() {
        let g = ModelGeometry::preset("llama-2-7b").unwrap();
        assert_eq!(g.bytes_per_token(), 524_288);
        assert_eq!(g.attention_kind(), AttentionKind::Mha);
    }

    #[test]
    fn gqa_and_mqa_shrink_the_cache() {
        let l3 = ModelGeometry::preset("llama-3-8b").unwrap();
        assert_eq!(l3.bytes_per_token(), 131_072);
        assert_eq!(l3.attention_kind(), AttentionKind::Gqa { group_size: 4 });
        let f = ModelGeometry::preset("falcon-7b").unwrap();
        assert_eq!(f.bytes_per_token(), 2 * 32 * 64 * 2);
        assert_eq!(f.attention_kind(), AttentionKind::Mqa);
    }

    #[test]
    fn all_presets_validate() {
        for p in ModelGeometry::PRESETS {
            ModelGeometry::preset(p).unwrap().validate().unwrap();
        }
        for p in HybridModelGeometry::PRESETS {
            let h = HybridModelGeometry::preset(p).unwrap();
            assert!(h.savings_vs_full(32_768) > 0.5, "{p} should save >50% at 32k");
        }
    }

    #[test]
    fn int4_is_half_of_int8() {
        let mut g8 = ModelGeometry::preset("llama-3-8b").unwrap();
        g8.dtype = DType::Int8;
        let mut g4 = g8.clone();
        g4.dtype = DType::Int4;
        assert_eq!(g4.bytes_per_token() * 2, g8.bytes_per_token());
    }

    #[test]
    fn validate_rejects_bad_heads() {
        let mut g = ModelGeometry::preset("tiny").unwrap();
        g.num_query_heads = 3;
        assert!(g.validate().is_err());
        g.num_kv_heads = 0;
        assert!(g.validate().is_err());
    }

    #[test]
    fn estimate_rounds_to_blocks() {
        let g = ModelGeometry::preset("llama-3-8b").unwrap();
        let e = estimate(&g, 16, &[1, 16, 17], 2048);
        assert_eq!(e.total_tokens, 34);
        assert_eq!(e.blocks, 1 + 1 + 2);
        assert_eq!(e.paged_bytes, 4 * 16 * g.bytes_per_token());
        assert_eq!(e.reserved_bytes, 3 * 2048 * g.bytes_per_token());
        assert!((e.paged_internal_fragmentation() - (1.0 - 34.0 / 64.0)).abs() < 1e-12);
    }

    #[test]
    fn dtype_parse_roundtrip() {
        for d in [
            DType::F32,
            DType::F16,
            DType::BF16,
            DType::Fp8,
            DType::Int8,
            DType::Int4,
        ] {
            assert_eq!(DType::parse(&d.to_string()), Some(d));
        }
        assert_eq!(DType::parse("nope"), None);
        assert_eq!(DType::parse("int8"), Some(DType::Int8));
        assert_eq!(DType::parse("i8"), Some(DType::Int8));
        assert_eq!(DType::parse("q4"), Some(DType::Int4));
    }
}
