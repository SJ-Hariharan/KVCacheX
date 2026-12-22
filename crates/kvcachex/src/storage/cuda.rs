//! CUDA device storage (feature `cuda`).
//!
//! KV values live in device allocations with the same block layout as [`super::CpuKvStorage`]:
//! F32 uses a float buffer, F16 uses IEEE half bit patterns, and int8 uses a byte payload plus
//! one f32 scale per head vector. Host slot transfers encode/decode these formats. Split-K
//! attention currently reads F32 only; fused F16/int8 attention and device int8 writes are pending.
//!
//! | operation | data movement |
//! |---|---|
//! | `write_slots` | host → device (`cuMemcpyHtoDAsync`), one transfer per K/V plane |
//! | `read_slots_into` | device → host (`cuMemcpyDtoHAsync`) + stream synchronize |
//! | `copy_block` (copy-on-write) | **device → device** (`cuMemcpyDtoDAsync`) of the whole block, no host round trip |
//! | `synchronize` | `cuStreamSynchronize`, surfaces deferred errors |
//! | `write_slots_from_device` / `read_slots_to_device` | **device → device**, for callers whose K/V already live on the GPU (for example an inference runtime's tensors) |
//!
//! [`CudaKvStorage::on_stream`] puts the storage on a caller's stream (for example Candle's), so its
//! copies are ordered with that runtime's kernels without extra synchronization.
//!
//! Implemented with `cudarc`'s safe driver API, which loads `libcuda` at run time. This crate
//! keeps `unsafe_code = "forbid"`; the `unsafe` FFI lives in `cudarc`. `cudarc` panics if
//! `libcuda` cannot be loaded, and its presence probe is an `unsafe fn`. We therefore call
//! the first driver function under [`std::panic::catch_unwind`] and report
//! [`StorageError::Unavailable`] instead. The library load runs inside a `OnceLock` initializer that
//! panicked, so the lock stays uninitialized and is not poisoned. The default panic hook still
//! prints cudarc's message to stderr.
//!
//! Host buffers passed to writes are ordinary pageable memory. Per the CUDA driver API
//! synchronization rules, a host-to-device copy from pageable memory returns once the source
//! has been staged, so the caller may reuse the buffer immediately.

use std::panic::{catch_unwind, AssertUnwindSafe};
use std::sync::Arc;

use cudarc::driver::{CudaContext, CudaSlice, CudaStream, CudaView, CudaViewMut, DriverError};

use super::{BlockLayout, KvStorage, Residency, StorageError, StorageFormat};
use crate::geometry::ModelGeometry;
use crate::manager::BlockCopy;
use crate::pool::BlockId;

/// Properties of a CUDA device, as reported by the driver.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CudaDeviceInfo {
    /// Ordinal used to query this device.
    pub ordinal: usize,
    /// Number of CUDA devices visible to the driver.
    pub device_count: usize,
    /// Device name reported by the driver.
    pub name: String,
    /// Major and minor compute capability.
    pub compute_capability: (i32, i32),
    /// Total device memory in bytes.
    pub total_mem_bytes: usize,
    /// Free device memory in bytes at query time.
    pub free_mem_bytes: usize,
}

fn dev(what: &str, e: DriverError) -> StorageError {
    StorageError::Device(format!("{what}: {e}"))
}

/// Runs the first driver call(s), converting cudarc's "library not found" panic into an error.
fn guarded<T>(f: impl FnOnce() -> Result<T, DriverError>) -> Result<T, StorageError> {
    match catch_unwind(AssertUnwindSafe(f)) {
        Ok(Ok(v)) => Ok(v),
        Ok(Err(e)) => Err(StorageError::Unavailable(format!("CUDA driver error: {e}"))),
        Err(p) => {
            let msg = p
                .downcast_ref::<String>()
                .cloned()
                .or_else(|| p.downcast_ref::<&str>().map(|s| s.to_string()))
                .unwrap_or_else(|| "unknown panic".into());
            Err(StorageError::Unavailable(format!(
                "CUDA driver library could not be loaded: {msg}"
            )))
        }
    }
}

/// Number of CUDA devices visible to the driver. `Err(Unavailable)` if there is no driver.
pub fn device_count() -> Result<usize, StorageError> {
    guarded(CudaContext::device_count).map(|n| n.max(0) as usize)
}

fn open(ordinal: usize) -> Result<(Arc<CudaContext>, usize), StorageError> {
    let count = device_count()?;
    if count == 0 {
        return Err(StorageError::Unavailable(
            "driver loaded but no CUDA device is visible".into(),
        ));
    }
    if ordinal >= count {
        return Err(StorageError::Unavailable(format!(
            "device ordinal {ordinal} requested, {count} visible"
        )));
    }
    let ctx = guarded(|| CudaContext::new(ordinal))?;
    Ok((ctx, count))
}

/// Queries device `ordinal`. Fails with `Unavailable` when no driver or device is present.
pub fn device_info(ordinal: usize) -> Result<CudaDeviceInfo, StorageError> {
    let (ctx, device_count) = open(ordinal)?;
    let name = ctx.name().map_err(|e| dev("cuDeviceGetName", e))?;
    let compute_capability = ctx
        .compute_capability()
        .map_err(|e| dev("compute capability", e))?;
    let (free_mem_bytes, total_mem_bytes) = ctx.mem_get_info().map_err(|e| dev("cuMemGetInfo", e))?;
    Ok(CudaDeviceInfo {
        ordinal,
        device_count,
        name,
        compute_capability,
        total_mem_bytes,
        free_mem_bytes,
    })
}

/// KV storage resident in CUDA device memory.
pub struct CudaKvStorage {
    // Field order matters for drop: free the buffers, then the stream, then the context.
    buffers: CudaBuffers,
    stream: Arc<CudaStream>,
    ctx: Arc<CudaContext>,
    layout: BlockLayout,
    head_dim: usize,
    ordinal: usize,
}

/// Physical buffers owned by a CUDA KV pool.
#[derive(Debug)]
pub enum CudaBuffers {
    /// IEEE binary32 payload.
    F32(CudaSlice<f32>),
    /// IEEE binary16 payload encoded as `u16` bits.
    F16(CudaSlice<u16>),
    /// Int8 payload and one f32 absmax scale per head vector.
    Int8 {
        /// Quantized payload.
        q: CudaSlice<i8>,
        /// Per-vector scale payload.
        scales: CudaSlice<f32>,
    },
}

/// Borrowed CUDA pool view for kernels.
#[derive(Debug, Clone, Copy)]
pub enum DevicePool<'a> {
    /// IEEE binary32 payload.
    F32(&'a CudaSlice<f32>),
    /// IEEE binary16 payload encoded as `u16` bits.
    F16(&'a CudaSlice<u16>),
    /// Int8 payload and vector scales.
    Int8 {
        /// Quantized payload.
        q: &'a CudaSlice<i8>,
        /// Per-vector scale payload.
        scales: &'a CudaSlice<f32>,
    },
}

/// Mutable typed view for kernels that write the pool in place (for example a quantizing write
/// kernel). F32 pools are written with device copies ([`CudaKvStorage::write_slots_from_device`]).
#[derive(Debug)]
pub enum DevicePoolMut<'a> {
    /// IEEE binary32 payload.
    F32(&'a mut CudaSlice<f32>),
    /// IEEE binary16 payload encoded as `u16` bits.
    F16(&'a mut CudaSlice<u16>),
    /// Int8 payload and vector scales.
    Int8 {
        /// Quantized payload.
        q: &'a mut CudaSlice<i8>,
        /// Per-vector scale payload.
        scales: &'a mut CudaSlice<f32>,
    },
}

/// Device representation supported by CUDA storage.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum CudaKvFormat {
    /// IEEE binary32.
    #[default]
    F32,
    /// IEEE binary16.
    F16,
    /// Int8 with one absmax scale per token and KV head.
    Int8,
}

fn allocate_buffers(
    stream: &Arc<CudaStream>,
    total: usize,
    head_dim: usize,
    format: CudaKvFormat,
) -> Result<CudaBuffers, StorageError> {
    let alloc_err = |n: usize, e| dev(&format!("allocating {n} bytes"), e);
    match format {
        CudaKvFormat::F32 => stream
            .alloc_zeros::<f32>(total)
            .map(CudaBuffers::F32)
            .map_err(|e| alloc_err(total * 4, e)),
        CudaKvFormat::F16 => stream
            .alloc_zeros::<u16>(total)
            .map(CudaBuffers::F16)
            .map_err(|e| alloc_err(total * 2, e)),
        CudaKvFormat::Int8 => {
            let q = stream.alloc_zeros::<i8>(total).map_err(|e| alloc_err(total, e))?;
            let scales_len = total.checked_div(head_dim).ok_or(StorageError::SizeOverflow)?;
            let scales = stream
                .alloc_zeros::<f32>(scales_len)
                .map_err(|e| alloc_err(scales_len * 4, e))?;
            Ok(CudaBuffers::Int8 { q, scales })
        }
    }
}

impl std::fmt::Debug for CudaKvStorage {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("CudaKvStorage")
            .field("ordinal", &self.ordinal)
            .field("layout", &self.layout)
            .field("format", &self.format())
            .finish()
    }
}

impl CudaKvStorage {
    /// Allocates zeroed device storage for `num_blocks` blocks on device `ordinal`.
    ///
    /// Errors: `Unavailable` (no driver/device), `SizeOverflow`, or `Device` (for example,
    /// `CUDA_ERROR_OUT_OF_MEMORY`). No partial allocation is left behind on error.
    pub fn new(
        geom: &ModelGeometry,
        block_size: u32,
        num_blocks: u32,
        ordinal: usize,
    ) -> Result<Self, StorageError> {
        Self::new_with_format(geom, block_size, num_blocks, ordinal, CudaKvFormat::F32)
    }

    /// Allocates a CUDA pool in `format` on device `ordinal`.
    pub fn new_with_format(
        geom: &ModelGeometry,
        block_size: u32,
        num_blocks: u32,
        ordinal: usize,
        format: CudaKvFormat,
    ) -> Result<Self, StorageError> {
        let layout = BlockLayout::new(geom, block_size, num_blocks);
        let total = layout.total_elems()?;
        layout.total_bytes()?;
        if total == 0 {
            return Err(StorageError::OutOfRange {
                what: "storage elements",
                value: 0,
                limit: 0,
            });
        }
        let (ctx, _) = open(ordinal)?;
        let stream = ctx.default_stream();
        let buffers = allocate_buffers(&stream, total, geom.head_dim as usize, format)?;
        stream
            .synchronize()
            .map_err(|e| dev("synchronize after allocation", e))?;
        Ok(CudaKvStorage {
            buffers,
            stream,
            ctx,
            layout,
            head_dim: geom.head_dim as usize,
            ordinal,
        })
    }

    /// Allocates zeroed device storage on an existing stream (and its context), so that its
    /// copies are ordered with other work on that stream.
    pub fn on_stream(
        stream: Arc<CudaStream>,
        geom: &ModelGeometry,
        block_size: u32,
        num_blocks: u32,
    ) -> Result<Self, StorageError> {
        Self::on_stream_with_format(stream, geom, block_size, num_blocks, CudaKvFormat::F32)
    }

    /// Allocates a CUDA pool in `format` on an existing stream (and its context).
    pub fn on_stream_with_format(
        stream: Arc<CudaStream>,
        geom: &ModelGeometry,
        block_size: u32,
        num_blocks: u32,
        format: CudaKvFormat,
    ) -> Result<Self, StorageError> {
        let layout = BlockLayout::new(geom, block_size, num_blocks);
        let total = layout.total_elems()?;
        layout.total_bytes()?;
        if total == 0 {
            return Err(StorageError::OutOfRange {
                what: "storage elements",
                value: 0,
                limit: 0,
            });
        }
        let ctx = stream.context().clone();
        let ordinal = ctx.ordinal();
        let buffers = allocate_buffers(&stream, total, geom.head_dim as usize, format)?;
        Ok(CudaKvStorage {
            buffers,
            stream,
            ctx,
            layout,
            head_dim: geom.head_dim as usize,
            ordinal,
        })
    }

    /// The stream all copies of this storage are queued on.
    pub fn stream(&self) -> &Arc<CudaStream> {
        &self.stream
    }

    /// The whole device pool, read-only, laid out as [`BlockLayout`] describes. For kernels that
    /// read K/V in place (for example paged attention through a block table); queue such reads on
    /// [`Self::stream`] so they are ordered with this storage's writes and copies.
    pub fn device_buffer(&self) -> Option<&CudaSlice<f32>> {
        match &self.buffers {
            CudaBuffers::F32(b) => Some(b),
            _ => None,
        }
    }

    /// Typed device pool for CUDA kernels.
    pub fn device_pool(&self) -> DevicePool<'_> {
        match &self.buffers {
            CudaBuffers::F32(b) => DevicePool::F32(b),
            CudaBuffers::F16(b) => DevicePool::F16(b),
            CudaBuffers::Int8 { q, scales } => DevicePool::Int8 { q, scales },
        }
    }

    /// Typed mutable device pool, for kernels that write slots in place. Queue such writes on
    /// [`Self::stream`]; the caller is responsible for writing only slots of blocks it owns (the
    /// cache manager's block table for the sequence).
    pub fn device_pool_mut(&mut self) -> DevicePoolMut<'_> {
        match &mut self.buffers {
            CudaBuffers::F32(b) => DevicePoolMut::F32(b),
            CudaBuffers::F16(b) => DevicePoolMut::F16(b),
            CudaBuffers::Int8 { q, scales } => DevicePoolMut::Int8 { q, scales },
        }
    }

    /// Physical CUDA representation, including the int8 format that `StorageFormat` does not
    /// describe because it has auxiliary per-vector scales.
    pub fn cuda_format(&self) -> CudaKvFormat {
        match &self.buffers {
            CudaBuffers::F32(_) => CudaKvFormat::F32,
            CudaBuffers::F16(_) => CudaKvFormat::F16,
            CudaBuffers::Int8 { .. } => CudaKvFormat::Int8,
        }
    }

    /// Stores K and V for `n = k.len() / width` consecutive slots from **device** buffers
    /// (device-to-device, queued on this storage's stream; no synchronization).
    pub fn write_slots_from_device(
        &mut self,
        block: BlockId,
        slot: u32,
        layer: u32,
        k: &CudaView<'_, f32>,
        v: &CudaView<'_, f32>,
    ) -> Result<(), StorageError> {
        let (ko, vo, n) = self.layout.slot_range(block, slot, layer, k.len(), v.len())?;
        let CudaBuffers::F32(buf) = &mut self.buffers else {
            return Err(StorageError::Unsupported(
                "write_slots_from_device requires F32 storage".into(),
            ));
        };
        let len = buf.len();
        for (off, src, what) in [(ko, k, "D2D write (K)"), (vo, v, "D2D write (V)")] {
            let mut dst = buf.try_slice_mut(off..off + n).ok_or(StorageError::OutOfRange {
                what: "device offset",
                value: off + n,
                limit: len,
            })?;
            self.stream.memcpy_dtod(src, &mut dst).map_err(|e| dev(what, e))?;
        }
        Ok(())
    }

    /// D2D copy of binary16 K/V data into an F16 pool.
    pub fn write_slots_from_device_f16(
        &mut self,
        block: BlockId,
        slot: u32,
        layer: u32,
        k: &CudaView<'_, u16>,
        v: &CudaView<'_, u16>,
    ) -> Result<(), StorageError> {
        let (ko, vo, n) = self.layout.slot_range(block, slot, layer, k.len(), v.len())?;
        let CudaBuffers::F16(buf) = &mut self.buffers else {
            return Err(StorageError::Unsupported(
                "write_slots_from_device_f16 requires F16 storage".into(),
            ));
        };
        let len = buf.len();
        for (off, src, what) in [(ko, k, "D2D write (F16 K)"), (vo, v, "D2D write (F16 V)")] {
            let mut dst = buf.try_slice_mut(off..off + n).ok_or(StorageError::OutOfRange {
                what: "device offset",
                value: off + n,
                limit: len,
            })?;
            self.stream.memcpy_dtod(src, &mut dst).map_err(|e| dev(what, e))?;
        }
        Ok(())
    }

    /// Copies K and V of `n = k_out.len() / width` consecutive slots into **device** buffers
    /// (device-to-device, queued on this storage's stream; no synchronization).
    pub fn read_slots_to_device(
        &self,
        block: BlockId,
        slot: u32,
        layer: u32,
        k_out: &mut CudaViewMut<'_, f32>,
        v_out: &mut CudaViewMut<'_, f32>,
    ) -> Result<(), StorageError> {
        let CudaBuffers::F32(buf) = &self.buffers else {
            return Err(StorageError::Unsupported(
                "read_slots_to_device requires F32 storage".into(),
            ));
        };
        let (ko, vo, n) = self
            .layout
            .slot_range(block, slot, layer, k_out.len(), v_out.len())?;
        let plane = |off: usize| {
            buf.try_slice(off..off + n).ok_or(StorageError::OutOfRange {
                what: "device offset",
                value: off + n,
                limit: buf.len(),
            })
        };
        let (ks, vs) = (plane(ko)?, plane(vo)?);
        self.stream
            .memcpy_dtod(&ks, k_out)
            .map_err(|e| dev("D2D read (K)", e))?;
        self.stream
            .memcpy_dtod(&vs, v_out)
            .map_err(|e| dev("D2D read (V)", e))?;
        Ok(())
    }

    /// CUDA device ordinal backing this storage.
    pub fn ordinal(&self) -> usize {
        self.ordinal
    }

    /// Bytes of device memory held by this storage.
    pub fn device_bytes(&self) -> usize {
        match &self.buffers {
            CudaBuffers::F32(b) => b.num_bytes(),
            CudaBuffers::F16(b) => b.num_bytes(),
            CudaBuffers::Int8 { q, scales } => q.num_bytes() + scales.num_bytes(),
        }
    }

    /// Current `(free, total)` device memory, as reported by the driver.
    pub fn mem_info(&self) -> Result<(usize, usize), StorageError> {
        self.ctx.mem_get_info().map_err(|e| dev("cuMemGetInfo", e))
    }
}

impl KvStorage for CudaKvStorage {
    fn layout(&self) -> &BlockLayout {
        &self.layout
    }

    fn residency(&self) -> Residency {
        Residency::CudaDevice {
            ordinal: self.ordinal,
        }
    }

    fn format(&self) -> StorageFormat {
        match &self.buffers {
            CudaBuffers::F32(_) => StorageFormat::F32,
            CudaBuffers::F16(_) => StorageFormat::F16,
            CudaBuffers::Int8 { .. } => StorageFormat::Int8,
        }
    }

    fn storage_bytes(&self) -> usize {
        self.device_bytes()
    }

    fn write_slots(
        &mut self,
        block: BlockId,
        slot: u32,
        layer: u32,
        k: &[f32],
        v: &[f32],
    ) -> Result<(), StorageError> {
        let (ko, vo, n) = self.layout.slot_range(block, slot, layer, k.len(), v.len())?;
        match &mut self.buffers {
            CudaBuffers::F32(buf) => {
                let len = buf.len();
                for (off, src, what) in [(ko, k, "H2D copy (K)"), (vo, v, "H2D copy (V)")] {
                    let mut dst = buf.try_slice_mut(off..off + n).ok_or(StorageError::OutOfRange {
                        what: "device offset",
                        value: off + n,
                        limit: len,
                    })?;
                    self.stream.memcpy_htod(src, &mut dst).map_err(|e| dev(what, e))?;
                }
            }
            CudaBuffers::F16(buf) => {
                let len = buf.len();
                for (off, src, what) in [(ko, k, "H2D copy (F16 K)"), (vo, v, "H2D copy (F16 V)")] {
                    super::format::check(StorageFormat::F16, src).map_err(|e| {
                        StorageError::Unrepresentable {
                            what,
                            index: e.index,
                            value_bits: e.value.to_bits(),
                            format: StorageFormat::F16,
                        }
                    })?;
                    let mut packed = vec![0u16; n];
                    super::format::encode_f16(src, &mut packed);
                    let mut dst = buf.try_slice_mut(off..off + n).ok_or(StorageError::OutOfRange {
                        what: "device offset",
                        value: off + n,
                        limit: len,
                    })?;
                    self.stream
                        .memcpy_htod(&packed, &mut dst)
                        .map_err(|e| dev(what, e))?;
                }
            }
            CudaBuffers::Int8 { q, scales } => {
                let hd = self.head_dim;
                let q_len = q.len();
                let scales_len = scales.len();
                for (off, src, what) in [(ko, k, "H2D copy (int8 K)"), (vo, v, "H2D copy (int8 V)")] {
                    if let Some(index) = src.iter().position(|x| !x.is_finite()) {
                        return Err(StorageError::Unrepresentable {
                            what,
                            index,
                            value_bits: src[index].to_bits(),
                            format: StorageFormat::F32,
                        });
                    }
                    let mut packed = vec![0i8; n];
                    let mut ss = vec![0f32; n / hd];
                    super::format::encode_int8(src, &mut packed, &mut ss, hd);
                    let mut qdst = q.try_slice_mut(off..off + n).ok_or(StorageError::OutOfRange {
                        what: "device offset",
                        value: off + n,
                        limit: q_len,
                    })?;
                    self.stream
                        .memcpy_htod(&packed, &mut qdst)
                        .map_err(|e| dev(what, e))?;
                    let soff = off / hd;
                    let mut sdst =
                        scales
                            .try_slice_mut(soff..soff + ss.len())
                            .ok_or(StorageError::OutOfRange {
                                what: "scale offset",
                                value: soff + ss.len(),
                                limit: scales_len,
                            })?;
                    self.stream
                        .memcpy_htod(&ss, &mut sdst)
                        .map_err(|e| dev("H2D scales", e))?;
                }
            }
        }
        Ok(())
    }

    fn read_slots_into(
        &self,
        block: BlockId,
        slot: u32,
        layer: u32,
        k_out: &mut [f32],
        v_out: &mut [f32],
    ) -> Result<(), StorageError> {
        let (ko, vo, n) = self
            .layout
            .slot_range(block, slot, layer, k_out.len(), v_out.len())?;
        match &self.buffers {
            CudaBuffers::F32(buf) => {
                for (off, out, what) in [(ko, k_out, "D2H copy (K)"), (vo, v_out, "D2H copy (V)")] {
                    let src = buf.try_slice(off..off + n).ok_or(StorageError::OutOfRange {
                        what: "device offset",
                        value: off + n,
                        limit: buf.len(),
                    })?;
                    self.stream.memcpy_dtoh(&src, out).map_err(|e| dev(what, e))?;
                }
            }
            CudaBuffers::F16(buf) => {
                for (off, out, what) in [(ko, k_out, "D2H copy (F16 K)"), (vo, v_out, "D2H copy (F16 V)")] {
                    let src = buf.try_slice(off..off + n).ok_or(StorageError::OutOfRange {
                        what: "device offset",
                        value: off + n,
                        limit: buf.len(),
                    })?;
                    let mut packed = vec![0u16; n];
                    self.stream
                        .memcpy_dtoh(&src, &mut packed)
                        .map_err(|e| dev(what, e))?;
                    super::format::decode_f16(&packed, out);
                }
            }
            CudaBuffers::Int8 { q, scales } => {
                let hd = self.head_dim;
                for (off, out, what) in [(ko, k_out, "D2H copy (int8 K)"), (vo, v_out, "D2H copy (int8 V)")] {
                    let src = q.try_slice(off..off + n).ok_or(StorageError::OutOfRange {
                        what: "device offset",
                        value: off + n,
                        limit: q.len(),
                    })?;
                    let mut packed = vec![0i8; n];
                    self.stream
                        .memcpy_dtoh(&src, &mut packed)
                        .map_err(|e| dev(what, e))?;
                    let soff = off / hd;
                    let sslice = scales
                        .try_slice(soff..soff + n / hd)
                        .ok_or(StorageError::OutOfRange {
                            what: "scale offset",
                            value: soff + n / hd,
                            limit: scales.len(),
                        })?;
                    let mut ss = vec![0f32; n / hd];
                    self.stream
                        .memcpy_dtoh(&sslice, &mut ss)
                        .map_err(|e| dev("D2H scales", e))?;
                    super::format::decode_int8(&packed, &ss, out, hd);
                }
            }
        }
        self.stream
            .synchronize()
            .map_err(|e| dev("synchronize after D2H", e))
    }

    fn copy_block(&mut self, copy: BlockCopy) -> Result<(), StorageError> {
        let (s, d) = self.layout.check_copy(copy)?;
        let be = self.layout.block_elems();
        // src != dst, so the two blocks lie on opposite sides of the later block's start.
        // Split there to get a shared view of src and an exclusive view of dst.
        macro_rules! copy_payload {
            ($buf:expr, $src_off:expr, $dst_off:expr, $copy_len:expr, $elem_block:expr) => {{
                let buf = $buf;
                let src_off = $src_off;
                let dst_off = $dst_off;
                let copy_len = $copy_len;
                let split_at = s.max(d) * $elem_block;
                let len = buf.len();
                let (mut lo, mut hi) = buf
                    .try_split_at_mut(split_at)
                    .ok_or(StorageError::OutOfRange {
                        what: "device split",
                        value: split_at,
                        limit: len,
                    })?;
                if s < d {
                    let src = lo
                        .try_slice(src_off..src_off + copy_len)
                        .ok_or(StorageError::OutOfRange {
                            what: "device source block",
                            value: src_off + copy_len,
                            limit: split_at,
                        })?;
                    let mut dst = hi
                        .try_slice_mut(0..copy_len)
                        .ok_or(StorageError::OutOfRange {
                            what: "device destination block",
                            value: copy_len,
                            limit: len - split_at,
                        })?;
                    self.stream
                        .memcpy_dtod(&src, &mut dst)
                        .map_err(|e| dev("D2D block copy", e))
                } else {
                    let src = hi.try_slice(0..copy_len).ok_or(StorageError::OutOfRange {
                        what: "device source block",
                        value: copy_len,
                        limit: len - split_at,
                    })?;
                    let mut dst =
                        lo.try_slice_mut(dst_off..dst_off + copy_len)
                            .ok_or(StorageError::OutOfRange {
                                what: "device destination block",
                                value: dst_off + copy_len,
                                limit: split_at,
                            })?;
                    self.stream
                        .memcpy_dtod(&src, &mut dst)
                        .map_err(|e| dev("D2D block copy", e))
                }
            }};
        }
        match &mut self.buffers {
            CudaBuffers::F32(buf) => copy_payload!(buf, s * be, d * be, be, be),
            CudaBuffers::F16(buf) => copy_payload!(buf, s * be, d * be, be, be),
            CudaBuffers::Int8 { q, scales } => {
                let hd = self.head_dim;
                copy_payload!(q, s * be, d * be, be, be)?;
                copy_payload!(scales, s * be / hd, d * be / hd, be / hd, be / hd)
            }
        }
    }

    fn synchronize(&self) -> Result<(), StorageError> {
        self.stream
            .synchronize()
            .map_err(|e| dev("cuStreamSynchronize", e))
    }
}
