//! Reference integration of KVCacheX with the [Candle](https://github.com/huggingface/candle)
//! inference runtime: Candle's llama2.c model (TinyStories checkpoints) generating text with its
//! K/V state held in KVCacheX blocks, checked against Candle's native KV cache.
//!
//! Scope: f32, batch size 1 per forward pass; CPU by default, CUDA with feature `cuda`. See
//! `README.md` in this directory for what this does and does not show.

#[cfg(feature = "cuda")]
pub mod cuda;
pub mod engine;
pub mod gguf;
pub mod model;
pub mod tokenizer;
pub mod weights;

pub use engine::{argmax, Engine, KvxEngine, NativeEngine, Prefill};
pub use gguf::{GgufMeta, NativeGgufEngine, PagedGgufEngine, PagedQuantizedLlama};
pub use model::{HostKv, KvState, KvTensors, PagedLlama};
pub use tokenizer::Tokenizer;
