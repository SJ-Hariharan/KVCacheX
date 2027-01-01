//! CUDA path (feature `cuda`): the model runs on Candle's CUDA backend, and K/V live in a KVCacheX
//! [`CudaKvStorage`] allocated on **Candle's own CUDA stream**.
//!
//! * New K/V are copied from Candle's device tensors into the sequence's blocks with
//!   device-to-device copies (`PagedKvCache::write_range_device`).
//! * **Paged attention (default):** attention reads K/V **in place from the paged pool** through
//!   the sequence's block table, with one `kvx-paged-attention` kernel launch per layer and step
//!   (causal, grouped-query aware). No K/V is copied for attention; the block table is uploaded
//!   (a few bytes) only when it changes. The kernel runs on Candle's stream, after the step's K/V
//!   writes, through a [`CustomOp1`] that returns the attention output as a Candle tensor.
//! * **Gather (`set_paged_attention(false)`):** attention gathers the sequence's K/V, in position
//!   order, into a **per-layer device buffer that is reused across steps** ([`KvState`]): one D2D
//!   copy per block run, written in place through an [`InplaceOp1`] on Candle's stream, then
//!   Candle's dense attention. The buffer is allocated once per layer (at the model's context
//!   length). Stream order makes the reuse safe.
//!
//! No K/V crosses PCIe. The only per-step device-to-host copy is the logits row used for greedy
//! sampling, which Candle's native path does too.

use std::cell::RefCell;
use std::sync::Arc;

use candle_core::{
    CpuStorage, CudaStorage, CustomOp1, DType, Device, IndexOp, InplaceOp1, Layout, Result, Shape, Storage,
    Tensor,
};
use candle_nn::VarBuilder;
use candle_transformers::models::llama2_c::Config;
use cudarc::driver::CudaStream;
use kvcachex::{
    geometry::ModelGeometry, CacheConfig, CudaKvFormat, CudaKvStorage, DevicePool, DevicePoolMut, KvStorage,
    PagedKvCache, SeqId, StorageError, StorageFormat,
};
use kvx_paged_attention::{Algorithm, KvPool, KvPoolMut, PagedAttention, PoolLayout, Query};

use crate::engine::KvxEngine;
use crate::model::{computed_of, geometry, kvx, KvState, KvTensors};

fn err(msg: impl std::fmt::Display) -> candle_core::Error {
    candle_core::Error::Msg(msg.to_string())
}

/// Candle's CUDA stream for `device` (fails on a non-CUDA device).
pub fn stream_of(device: &Device) -> Result<Arc<CudaStream>> {
    match device {
        Device::Cuda(d) => Ok(d.cuda_stream()),
        other => Err(err(format!("expected a CUDA device, got {other:?}"))),
    }
}

/// `(used, total)` device memory in bytes as reported by the driver (`cuMemGetInfo`).
pub fn device_memory(device: &Device) -> Result<(usize, usize)> {
    let (free, total) = stream_of(device)?
        .context()
        .mem_get_info()
        .map_err(|e| err(format!("cuMemGetInfo: {e}")))?;
    Ok((total - free, total))
}

/// Name and compute capability of the CUDA device behind `device`.
pub fn device_name(device: &Device) -> Result<(String, (i32, i32))> {
    let ctx = stream_of(device)?.context().clone();
    let name = ctx.name().map_err(|e| err(format!("cuDeviceGetName: {e}")))?;
    let cc = ctx
        .compute_capability()
        .map_err(|e| err(format!("compute capability: {e}")))?;
    Ok((name, cc))
}

fn to_cuda_format(format: StorageFormat) -> Result<CudaKvFormat> {
    match format {
        StorageFormat::F32 => Ok(CudaKvFormat::F32),
        StorageFormat::F16 => Ok(CudaKvFormat::F16),
        StorageFormat::Int8 => Ok(CudaKvFormat::Int8),
        other => Err(err(format!(
            "CUDA storage supports f32, f16, or int8 (got {other})"
        ))),
    }
}

/// Builds a CUDA [`KvState`] on `device`'s stream with `Algorithm::SplitK` (supporting F32,
/// F16, and Int8 device pools with no 12K context ceiling) and optional Tensor-Core Flash Prefill.
pub fn new_cuda_kv_state(
    device: &Device,
    geom: &ModelGeometry,
    kv: CacheConfig,
    format: StorageFormat,
    flash_prefill: bool,
) -> Result<KvState<CudaKvStorage>> {
    let stream = stream_of(device)?;
    let cuda_fmt = to_cuda_format(format)?;
    let storage =
        CudaKvStorage::on_stream_with_format(stream.clone(), geom, kv.block_size, kv.num_blocks, cuda_fmt)
            .map_err(|e| err(format!("allocating the KV pool: {e}")))?;
    let cache = PagedKvCache::with_storage(kv, storage).map_err(kvx)?;
    let mut paged = PagedAttention::with_algorithm(stream, Algorithm::SplitK).map_err(err)?;
    if flash_prefill {
        paged.set_flash_prefill(true).map_err(err)?;
    }
    let mut state = KvState::new(cache, geom.num_layers as usize, 4096);
    state.paged = Some(paged);
    state.paged_attention = true;
    Ok(state)
}

impl KvxEngine<CudaKvStorage> {
    /// CUDA engine (`f32` KV pool): `vb` must be on a CUDA device; the KV pool is allocated on
    /// Candle's stream with `Algorithm::SplitK` paged attention.
    pub fn new_cuda(vb: VarBuilder, cfg: Config, kv: CacheConfig) -> Result<Self> {
        Self::new_cuda_with_format(vb, cfg, kv, StorageFormat::F32)
    }

    /// CUDA engine storing K/V on GPU in `format` (`F32`, `F16`, or `Int8`) with `Algorithm::SplitK`
    /// paged attention and on-GPU quantizing writes.
    pub fn new_cuda_with_format(
        vb: VarBuilder,
        cfg: Config,
        kv: CacheConfig,
        format: StorageFormat,
    ) -> Result<Self> {
        let stream = stream_of(vb.device())?;
        let cuda_fmt = to_cuda_format(format)?;
        let storage = CudaKvStorage::on_stream_with_format(
            stream.clone(),
            &geometry(&cfg),
            kv.block_size,
            kv.num_blocks,
            cuda_fmt,
        )
        .map_err(|e| err(format!("allocating the KV pool: {e}")))?;
        let cache = PagedKvCache::with_storage(kv, storage).map_err(kvx)?;
        let mut engine = Self::with_cache(vb, cfg, cache)?;
        engine.kv.paged = Some(PagedAttention::with_algorithm(stream, Algorithm::SplitK).map_err(err)?);
        engine.kv.paged_attention = true;
        Ok(engine)
    }

    /// Enables or disables Tensor-Core paged Flash Prefill (`sm_75+`, `head_dim` 64 or 128).
    pub fn set_flash_prefill(&mut self, on: bool) -> Result<()> {
        if let Some(paged) = self.kv.paged.as_mut() {
            paged.set_flash_prefill(on).map_err(err)?;
        }
        Ok(())
    }
}

/// Borrows the f32 device buffer behind a contiguous CUDA tensor and runs `f` on it.
fn with_view<T>(t: &Tensor, f: impl FnOnce(&cudarc::driver::CudaView<'_, f32>) -> Result<T>) -> Result<T> {
    if t.dtype() != DType::F32 || !t.is_contiguous() {
        return Err(err("expected a contiguous f32 tensor"));
    }
    let (storage, layout) = t.storage_and_layout();
    let Storage::Cuda(cs) = &*storage else {
        return Err(err("expected a CUDA tensor"));
    };
    let slice = cs.as_cuda_slice::<f32>()?;
    let start = layout.start_offset();
    let view = slice
        .try_slice(start..start + t.elem_count())
        .ok_or_else(|| err("tensor view out of range"))?;
    f(&view)
}

/// Fills a gather buffer `(2, capacity, kv_heads, head_dim)` in place: K of positions `0..len` at
/// the start of the K half, V at the start of the V half. The copies are queued on the cache's
/// stream, which is Candle's stream, so they are ordered with every kernel that reads the buffer.
struct GatherInto<'a> {
    cache: RefCell<&'a mut PagedKvCache<CudaKvStorage>>,
    seq: SeqId,
    layer: u32,
    /// Elements to fill in each half (`len * kv_heads * head_dim`).
    n: usize,
    /// Elements in each half (`capacity * kv_heads * head_dim`).
    half: usize,
}

impl InplaceOp1 for GatherInto<'_> {
    fn name(&self) -> &'static str {
        "kvcachex-gather-into"
    }

    fn cpu_fwd(&self, _: &mut CpuStorage, _: &Layout) -> Result<()> {
        Err(err("kvcachex-gather-into runs on CUDA only"))
    }

    fn cuda_fwd(&self, storage: &mut CudaStorage, layout: &Layout) -> Result<()> {
        if !layout.is_contiguous()
            || layout.start_offset() != 0
            || layout.shape().elem_count() != 2 * self.half
        {
            return Err(err(
                "gather buffer must be a whole contiguous (2, capacity, ..) tensor",
            ));
        }
        if self.n > self.half {
            return Err(err(format!(
                "gather of {} elements exceeds buffer half {}",
                self.n, self.half
            )));
        }
        let slice = storage.as_cuda_slice_mut::<f32>()?;
        let (mut kh, mut vh) = slice
            .try_split_at_mut(self.half)
            .ok_or_else(|| err("gather buffer shorter than expected"))?;
        let mut k = kh
            .try_slice_mut(..self.n)
            .ok_or_else(|| err("K view out of range"))?;
        let mut v = vh
            .try_slice_mut(..self.n)
            .ok_or_else(|| err("V view out of range"))?;
        self.cache
            .borrow_mut()
            .gather_range_device(self.seq, 0, self.layer, &mut k, &mut v)
            .map_err(kvx)
    }
}

/// Runs the paged-attention kernel (F32, F16, or Int8) on a query tensor and returns its output.
struct PagedAttend<'a> {
    kernel: RefCell<&'a mut PagedAttention>,
    pool: KvPool<'a>,
    layout: PoolLayout,
    table: Vec<u32>,
    layer: usize,
    n_heads: usize,
    index_pos: usize,
    scale: f32,
}

impl CustomOp1 for PagedAttend<'_> {
    fn name(&self) -> &'static str {
        "kvcachex-paged-attention"
    }

    fn cpu_fwd(&self, _: &CpuStorage, _: &Layout) -> Result<(CpuStorage, Shape)> {
        Err(err("kvcachex-paged-attention runs on CUDA only"))
    }

    fn cuda_fwd(&self, q: &CudaStorage, layout: &Layout) -> Result<(CudaStorage, Shape)> {
        if !layout.is_contiguous() {
            return Err(err("paged attention needs a contiguous query"));
        }
        let elems = layout.shape().elem_count();
        let start = layout.start_offset();
        let qs = q.as_cuda_slice::<f32>()?;
        let qv = qs
            .try_slice(start..start + elems)
            .ok_or_else(|| err("query view out of range"))?;
        let stream = self.kernel.borrow().stream().clone();
        let mut out = stream
            .alloc_zeros::<f32>(elems)
            .map_err(|e| err(format!("allocating attention output: {e}")))?;
        let query = Query {
            layer: self.layer,
            n_heads: self.n_heads,
            index_pos: self.index_pos,
            block_table: &self.table,
            scale: self.scale,
        };
        self.kernel
            .borrow_mut()
            .forward_pool(self.pool, &self.layout, &query, &qv, &mut out.as_view_mut())
            .map_err(err)?;
        Ok((
            CudaStorage::wrap_cuda_slice(out, q.device.clone()),
            layout.shape().clone(),
        ))
    }
}

/// Device-resident K/V: all copies are device-to-device on Candle's stream. Attention reads the
/// paged pool in place (Split-K / Flash Prefill for F32, F16, or Int8) or gathers into one reused
/// buffer per layer (F32).
impl KvTensors for KvState<CudaKvStorage> {
    fn computed(&self, seq: SeqId) -> Result<usize> {
        computed_of(&self.cache, seq)
    }

    fn attend(&mut self, seq: SeqId, q: &Tensor, index_pos: usize, layer: u32) -> Result<Option<Tensor>> {
        if !self.paged_attention {
            return Ok(None);
        }
        let Some(kernel) = self.paged.as_mut() else {
            return Ok(None);
        };
        let (_, _, n_heads, head_dim) = q.dims4()?;
        let bl = self.cache.storage().layout();
        if head_dim == 0 || !bl.width.is_multiple_of(head_dim) {
            return Err(err(format!(
                "K/V width {} is not a multiple of head_dim {head_dim}",
                bl.width
            )));
        }
        let layout = PoolLayout {
            num_blocks: bl.num_blocks,
            layers: bl.layers,
            block_size: bl.block_size,
            kv_heads: bl.width / head_dim,
            head_dim,
        };
        let table: Vec<u32> = self
            .cache
            .manager()
            .block_table(seq)
            .map_err(kvx)?
            .iter()
            .map(|b| b.index())
            .collect();
        let pool = match self.cache.storage().device_pool() {
            DevicePool::F32(b) => KvPool::F32(b),
            DevicePool::F16(b) => KvPool::F16(b),
            DevicePool::Int8 { q, scales } => KvPool::Int8 { q, scales },
        };
        let q = q.contiguous()?;
        let y = q.apply_op1_no_bwd(&PagedAttend {
            kernel: RefCell::new(kernel),
            pool,
            layout,
            table,
            layer: layer as usize,
            n_heads,
            index_pos,
            scale: 1.0 / (head_dim as f32).sqrt(),
        })?;
        Ok(Some(y))
    }

    fn write(&mut self, seq: SeqId, start: usize, layer: u32, k: &Tensor, v: &Tensor) -> Result<()> {
        let fmt = self.cache.storage().cuda_format();
        if fmt == CudaKvFormat::F32 {
            let cache = &mut self.cache;
            return with_view(k, |kv| {
                with_view(v, |vv| {
                    cache.write_range_device(seq, start, layer, kv, vv).map_err(kvx)
                })
            });
        }
        let (_, n, kv_heads, head_dim) = k.dims4()?;
        let bl = self.cache.storage().layout();
        let layout = PoolLayout {
            num_blocks: bl.num_blocks,
            layers: bl.layers,
            block_size: bl.block_size,
            kv_heads,
            head_dim,
        };
        let kernel = self
            .paged
            .as_mut()
            .ok_or_else(|| err("F16/Int8 CUDA write requires PagedAttention kernel"))?;
        let cache = &mut self.cache;
        with_view(k, |kv| {
            with_view(v, |vv| {
                cache
                    .write_device_with(seq, start, n, layer, |table, pool_mut| {
                        let ids: Vec<u32> = table.iter().map(|b| b.index()).collect();
                        let kpool = match pool_mut {
                            DevicePoolMut::F32(b) => KvPoolMut::F32(b),
                            DevicePoolMut::F16(b) => KvPoolMut::F16(b),
                            DevicePoolMut::Int8 { q, scales } => KvPoolMut::Int8 { q, scales },
                        };
                        kernel
                            .write_kv(kpool, &layout, layer as usize, start, &ids, kv, vv)
                            .map_err(|e| StorageError::Device(e.to_string()))
                    })
                    .map_err(kvx)
            })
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
        let w = kv_heads * head_dim;
        let buf = {
            let slot = self
                .gather
                .get_mut(layer as usize)
                .ok_or_else(|| err(format!("layer {layer} out of range")))?;
            let reusable = match slot.as_ref() {
                Some(t) => {
                    let (two, cap, h, d) = t.dims4()?;
                    (two, h, d) == (2, kv_heads, head_dim) && cap >= len && t.device().same_device(device)
                }
                None => false,
            };
            if !reusable {
                let cap = self.gather_capacity.max(len);
                *slot = Some(Tensor::zeros((2, cap, kv_heads, head_dim), DType::F32, device)?);
                self.gather_allocations += 1;
            }
            slot.clone().ok_or_else(|| err("gather buffer missing"))?
        };
        let half = buf.dim(1)? * w;
        buf.inplace_op1(&GatherInto {
            cache: RefCell::new(&mut self.cache),
            seq,
            layer,
            n: len * w,
            half,
        })?;
        let k = buf.i(0)?.narrow(0, 0, len)?.unsqueeze(0)?;
        let v = buf.i(1)?.narrow(0, 0, len)?.unsqueeze(0)?;
        Ok((k, v))
    }
}
