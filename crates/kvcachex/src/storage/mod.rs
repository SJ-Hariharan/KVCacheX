//! KV tensor storage, separate from cache metadata.
//!
//! [`CacheManager`] decides *where* each token's KV lives. A [`KvStorage`] backend holds the
//! values. Backends:
//!
//! * [`CpuKvStorage`]: host memory (always available).
//! * `CudaKvStorage` (feature `cuda`): one device allocation per cache on an NVIDIA GPU. KV values
//!   stay on the device. Copy-on-write block copies run device-to-device. Only explicit
//!   writes and reads cross PCIe.
//!
//! # Contract (see ADR-0005)
//!
//! * Layout of one block (row-major): `[layer][K=0|V=1][slot][kv_head * head_dim]`. The API
//!   exchanges `f32`; a backend stores elements in its [`StorageFormat`] (see [`mod@format`]).
//!   [`KvStorage::storage_bytes`] reports the bytes actually held.
//! * **Values are converted once, when written.** `copy_block` and moves to and from a host tier keep
//!   the stored bits, so a reader cannot tell how a position reached its block.
//! * Writes and reads cover `n >= 1` *consecutive slots of one block and one layer*, which are
//!   contiguous in this layout. A backend can move them with one transfer per K/V plane.
//! * Reads copy into caller buffers (`read_slots_into`). Borrowed access to stored values exists
//!   only where the values really are in host memory ([`CpuKvStorage::read`]).
//! * Every operation validates its arguments and returns [`StorageError`] instead of panicking.
//!   Device backends may queue work asynchronously; [`KvStorage::synchronize`] waits for it and
//!   reports deferred device errors. `read_slots_into` returns only after the data is in the
//!   caller's buffers.
//! * `copy_block` copies at least the first `copy.slots` slots of every (layer, K/V) plane from
//!   `src` to `dst`. A backend may copy the whole block. Slots at or beyond `copy.slots` in
//!   `dst` are unspecified afterwards (they are never read before being written).

mod cpu;
#[cfg(feature = "cuda-api")]
pub mod cuda;
pub mod format;

use std::fmt;
use std::sync::{Arc, OnceLock};

pub use cpu::{BlockOrder, CpuKvStorage, SlotsRef};
pub use format::StorageFormat;

use crate::error::CacheError;
use crate::geometry::ModelGeometry;
use crate::identity::{
    IdentityError, ModelIdentity, NamespaceRegistry, RequestIdentity, REGISTRY_NAMESPACE_BASE,
};
use crate::manager::{Admission, BlockCopy, CacheConfig, CacheManager, SeqId};
use crate::pool::BlockId;

/// Where a backend's KV values live.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Residency {
    /// Values are stored in host memory.
    Host,
    /// GPU device memory, by CUDA device ordinal.
    CudaDevice {
        /// CUDA device ordinal holding the values.
        ordinal: usize,
    },
}

/// Errors from a storage backend.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum StorageError {
    /// An index or length was outside the storage's shape. Nothing was transferred.
    OutOfRange {
        /// Name of the invalid index or length.
        what: &'static str,
        /// Supplied index or length.
        value: usize,
        /// Exclusive upper bound or expected limit.
        limit: usize,
    },
    /// Buffer length does not match `n_slots * token_width`. Nothing was transferred.
    ShapeMismatch {
        /// Name of the mismatched buffers.
        what: &'static str,
        /// Required element count.
        expected: usize,
        /// Supplied element count.
        got: usize,
    },
    /// Requested storage size overflows `usize`.
    SizeOverflow,
    /// No usable device (driver library missing, no device, or invalid ordinal).
    Unavailable(String),
    /// The device or driver reported an error (allocation, copy, synchronization).
    /// The backend's state should be treated as lost.
    Device(String),
    /// A finite value cannot be stored in the backend's format (it would overflow to infinity).
    /// Nothing was written.
    Unrepresentable {
        /// Name of the rejected plane or value set.
        what: &'static str,
        /// Index within the supplied values.
        index: usize,
        /// The rejected value's `f32` bits (`f32::from_bits` to recover it).
        value_bits: u32,
        /// Physical format that cannot represent the finite value.
        format: StorageFormat,
    },
    /// The backend does not support this operation or configuration (for example a borrowed
    /// `f32` read from `f16` storage, or `bf16` on the CUDA backend).
    Unsupported(String),
}

impl StorageError {
    /// True for errors after which the stored contents cannot be trusted.
    pub fn is_fatal(&self) -> bool {
        matches!(self, StorageError::Device(_))
    }
}

impl fmt::Display for StorageError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            StorageError::OutOfRange { what, value, limit } => {
                write!(f, "{what} {value} out of range (limit {limit})")
            }
            StorageError::ShapeMismatch { what, expected, got } => {
                write!(f, "{what}: expected {expected} elements, got {got}")
            }
            StorageError::SizeOverflow => f.write_str("storage size overflows usize"),
            StorageError::Unavailable(m) => write!(f, "storage device unavailable: {m}"),
            StorageError::Device(m) => write!(f, "device error: {m}"),
            StorageError::Unrepresentable {
                what,
                index,
                value_bits,
                format,
            } => write!(
                f,
                "{what}[{index}] = {:e} overflows {format} storage",
                f32::from_bits(*value_bits)
            ),
            StorageError::Unsupported(m) => write!(f, "unsupported: {m}"),
        }
    }
}

impl std::error::Error for StorageError {}

/// Source from which [`KvStorage::blocks_from_bytes`] pulls verified block payloads in parallel.
pub trait BlockSource: Sync {
    /// Streams block `index` in chunks to `put`. Returns `false` if reading or checksum failed.
    fn read_block(&self, index: usize, put: &mut dyn FnMut(&[u8])) -> bool;
}

/// Backend that stores KV tensors for physical blocks.
pub trait KvStorage {
    /// Shape of the storage.
    fn layout(&self) -> &BlockLayout;
    /// Reports whether values reside in host or CUDA device memory.
    fn residency(&self) -> Residency;

    /// Elements of K (or V) for one token in one layer (`num_kv_heads * head_dim`).
    fn token_width(&self) -> usize {
        self.layout().width
    }

    /// Physical format of stored values.
    fn format(&self) -> StorageFormat {
        StorageFormat::F32
    }

    /// Bytes this backend holds for K/V (payload plus any scales),
    /// excluding small fixed-size metadata. Defaults to the `f32` size of the layout.
    fn storage_bytes(&self) -> usize {
        self.layout().total_bytes().unwrap_or(usize::MAX)
    }

    /// Stores K and V for `n = k.len() / token_width` consecutive slots starting at `slot` in
    /// `block`, for one layer. For device backends this is a host-to-device transfer.
    fn write_slots(
        &mut self,
        block: BlockId,
        slot: u32,
        layer: u32,
        k: &[f32],
        v: &[f32],
    ) -> Result<(), StorageError>;

    /// Copies K and V of `n = k_out.len() / token_width` consecutive slots into the caller's
    /// buffers. For device backends this is a device-to-host transfer, complete on return.
    fn read_slots_into(
        &self,
        block: BlockId,
        slot: u32,
        layer: u32,
        k_out: &mut [f32],
        v_out: &mut [f32],
    ) -> Result<(), StorageError>;

    /// Copies block contents storage-side (device-to-device for device backends).
    fn copy_block(&mut self, copy: BlockCopy) -> Result<(), StorageError>;

    /// Waits for queued operations and reports deferred device errors.
    fn synchronize(&self) -> Result<(), StorageError> {
        Ok(())
    }

    /// Empty host storage in which [`crate::offload`] keeps up to `num_blocks` evicted blocks of this one.
    /// By default `f32`, from which every [`StorageFormat`] gets its stored bits back. A backend with a
    /// lossy format of its own must make sure that encoding a decoded value gives the same bits.
    fn new_host_tier(&self, num_blocks: u32) -> Result<CpuKvStorage, StorageError> {
        let layout = BlockLayout {
            num_blocks: num_blocks as usize,
            ..*self.layout()
        };
        CpuKvStorage::with_layout(layout, StorageFormat::F32, 1)
    }

    /// Copies a whole block to block `slot` of `tier`, which [`Self::new_host_tier`] made.
    ///
    /// The default goes through `f32`. [`CpuKvStorage`] moves its stored bytes instead, which saves
    /// conversions and tier memory; it has no public raw access for other backends to do the same.
    fn export_block(
        &self,
        block: BlockId,
        tier: &mut CpuKvStorage,
        slot: BlockId,
    ) -> Result<(), StorageError> {
        let l = *self.layout();
        let (mut k, mut v) = (vec![0f32; l.plane_elems()], vec![0f32; l.plane_elems()]);
        for layer in 0..l.layers as u32 {
            self.read_slots_into(block, 0, layer, &mut k, &mut v)?;
            tier.write_slots(slot, 0, layer, &k, &v)?;
        }
        Ok(())
    }

    /// Copies block `slot` of `tier` back into `block`; the inverse of [`Self::export_block`].
    fn import_block(
        &mut self,
        block: BlockId,
        tier: &CpuKvStorage,
        slot: BlockId,
    ) -> Result<(), StorageError> {
        let l = *self.layout();
        let (mut k, mut v) = (vec![0f32; l.plane_elems()], vec![0f32; l.plane_elems()]);
        for layer in 0..l.layers as u32 {
            tier.read_slots_into(slot, 0, layer, &mut k, &mut v)?;
            self.write_slots(block, 0, layer, &k, &v)?;
        }
        Ok(())
    }

    /// Bytes one block occupies in [`Self::block_to_bytes`] / [`Self::blocks_from_bytes`].
    fn block_bytes(&self) -> usize {
        self.layout().block_elems() * 4
    }

    /// Stable description of the byte layout produced by [`Self::block_to_bytes`] (format + order).
    /// Included in the disk tier identity so incompatible layouts are never mixed.
    fn bytes_format(&self) -> &'static str {
        "f32 [layer][k, v][slot][head][dim] nhd"
    }

    /// Serializes one whole block in little-endian bytes for persistence (default goes through `f32`).
    fn block_to_bytes(&self, block: BlockId, out: &mut Vec<u8>) -> Result<(), StorageError> {
        let l = *self.layout();
        let pe = l.plane_elems();
        let (mut k, mut v) = (vec![0f32; pe], vec![0f32; pe]);
        out.clear();
        out.reserve(self.block_bytes());
        for layer in 0..l.layers as u32 {
            self.read_slots_into(block, 0, layer, &mut k, &mut v)?;
            for x in k.iter().chain(&v) {
                out.extend_from_slice(&x.to_le_bytes());
            }
        }
        Ok(())
    }

    /// Restores blocks in order from `source`, stopping at the first block that fails verification.
    /// Returns how many leading blocks succeeded.
    fn blocks_from_bytes(
        &mut self,
        blocks: &[BlockId],
        source: &dyn BlockSource,
        _threads: usize,
    ) -> Result<usize, StorageError> {
        let l = *self.layout();
        let pe = l.plane_elems();
        let bytes = self.block_bytes();
        let mut raw = Vec::with_capacity(bytes);
        let (mut k, mut v) = (vec![0f32; pe], vec![0f32; pe]);
        for (i, &block) in blocks.iter().enumerate() {
            raw.clear();
            if !source.read_block(i, &mut |chunk| raw.extend_from_slice(chunk)) || raw.len() != bytes {
                return Ok(i);
            }
            let mut floats = raw.as_chunks::<4>().0.iter().map(|&c| f32::from_le_bytes(c));
            for layer in 0..l.layers as u32 {
                for dst in &mut k {
                    *dst = floats.next().unwrap_or(0.0);
                }
                for dst in &mut v {
                    *dst = floats.next().unwrap_or(0.0);
                }
                self.write_slots(block, 0, layer, &k, &v)?;
            }
        }
        Ok(blocks.len())
    }

    /// Like [`Self::write_slots`] when the caller already validated `k` and `v` via `format::check_kv`.
    fn write_slots_prechecked(
        &mut self,
        block: BlockId,
        slot: u32,
        layer: u32,
        k: &[f32],
        v: &[f32],
    ) -> Result<(), StorageError> {
        self.write_slots(block, slot, layer, k, v)
    }
}

/// Shape of a block-structured KV store and checked offset arithmetic shared by backends.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct BlockLayout {
    /// `num_kv_heads * head_dim`.
    pub width: usize,
    /// Transformer layers represented in each physical block.
    pub layers: usize,
    /// Token slots per physical block.
    pub block_size: usize,
    /// Number of physical blocks represented.
    pub num_blocks: usize,
}

impl BlockLayout {
    /// Builds the element layout from model dimensions and block capacity.
    pub fn new(geom: &ModelGeometry, block_size: u32, num_blocks: u32) -> Self {
        BlockLayout {
            width: geom.kv_elems_per_token_per_layer() as usize,
            layers: geom.num_layers as usize,
            block_size: block_size as usize,
            num_blocks: num_blocks as usize,
        }
    }

    /// Elements in one (layer, K/V) plane of a block.
    pub fn plane_elems(&self) -> usize {
        self.block_size * self.width
    }

    /// Elements in one block.
    pub fn block_elems(&self) -> usize {
        self.layers * 2 * self.plane_elems()
    }

    /// Total elements, with overflow checking.
    pub fn total_elems(&self) -> Result<usize, StorageError> {
        self.layers
            .checked_mul(2)
            .and_then(|x| x.checked_mul(self.block_size))
            .and_then(|x| x.checked_mul(self.width))
            .and_then(|x| x.checked_mul(self.num_blocks))
            .ok_or(StorageError::SizeOverflow)
    }

    /// Total bytes as `f32`, with overflow checking.
    pub fn total_bytes(&self) -> Result<usize, StorageError> {
        self.total_elems()?
            .checked_mul(4)
            .ok_or(StorageError::SizeOverflow)
    }

    /// Checks the physical index and returns it as `usize`.
    pub fn check_block(&self, block: BlockId) -> Result<usize, StorageError> {
        let b = block.index() as usize;
        if b >= self.num_blocks {
            return Err(StorageError::OutOfRange {
                what: "block",
                value: b,
                limit: self.num_blocks,
            });
        }
        Ok(b)
    }

    /// Validates a slot range and buffer pair, returning `(k_offset, v_offset, len)` in elements.
    pub fn slot_range(
        &self,
        block: BlockId,
        slot: u32,
        layer: u32,
        k_len: usize,
        v_len: usize,
    ) -> Result<(usize, usize, usize), StorageError> {
        let b = self.check_block(block)?;
        let layer = layer as usize;
        if layer >= self.layers {
            return Err(StorageError::OutOfRange {
                what: "layer",
                value: layer,
                limit: self.layers,
            });
        }
        if self.width == 0 || k_len == 0 || !k_len.is_multiple_of(self.width) {
            return Err(StorageError::ShapeMismatch {
                what: "k buffer (must be a non-zero multiple of token_width)",
                expected: self.width,
                got: k_len,
            });
        }
        if v_len != k_len {
            return Err(StorageError::ShapeMismatch {
                what: "v buffer",
                expected: k_len,
                got: v_len,
            });
        }
        let n = k_len / self.width;
        let slot = slot as usize;
        if slot >= self.block_size || n > self.block_size - slot {
            return Err(StorageError::OutOfRange {
                what: "slot range end",
                value: slot + n,
                limit: self.block_size,
            });
        }
        let base = b * self.block_elems() + slot * self.width;
        let k = base + (layer * 2) * self.plane_elems();
        let v = base + (layer * 2 + 1) * self.plane_elems();
        Ok((k, v, k_len))
    }

    /// Validates a block copy, returning `(src_block, dst_block)`.
    pub fn check_copy(&self, copy: BlockCopy) -> Result<(usize, usize), StorageError> {
        let s = self.check_block(copy.src)?;
        let d = self.check_block(copy.dst)?;
        if s == d {
            return Err(StorageError::OutOfRange {
                what: "copy dst (equals src)",
                value: d,
                limit: d,
            });
        }
        if copy.slots as usize > self.block_size {
            return Err(StorageError::OutOfRange {
                what: "copy slots",
                value: copy.slots as usize,
                limit: self.block_size,
            });
        }
        Ok((s, d))
    }
}

/// Metadata manager plus tensor storage, with writes checked against the block table.
///
/// This is the interface an inference runtime would use. It applies copy-on-write copies
/// automatically and refuses writes to computed (possibly shared) positions.
///
/// **Failure handling.** Argument errors from the storage are returned and change nothing.
/// The cache is **poisoned** after
///
/// * a *fatal* storage error ([`StorageError::is_fatal`]) from any operation, reads included
///   (device state can no longer be trusted), or
/// * **any** error from a copy-on-write `copy_block`, fatal or not: the manager has already
///   pointed the block table at the copy target, so the sequence's tail would otherwise read an
///   uncopied block.
///
/// A poisoned cache returns [`CacheError::Poisoned`] from every data or lifecycle call, rather
/// than serving possibly corrupt KV. Metadata accessors keep working for diagnosis.
#[derive(Debug)]
pub struct PagedKvCache<S: KvStorage = CpuKvStorage> {
    pub(crate) manager: CacheManager,
    pub(crate) storage: Arc<S>,
    /// Set once, never cleared. A `OnceLock` so `&self` reads can poison on fatal errors.
    poisoned: OnceLock<StorageError>,
    /// Optional host offload tier ([`crate::offload`]).
    pub(crate) host: Option<crate::offload::HostTier>,
    /// Optional live sequence preemption swap tier ([`crate::swap`]).
    pub(crate) swap: Option<crate::swap::SwapTier>,
    /// Optional persistent SHA-256 content-addressed disk tier ([`crate::disk`]).
    pub(crate) disk: Option<crate::disk::DiskTier>,
    /// Optional identity registry ([`crate::identity`]).
    registry: Option<NamespaceRegistry>,
}

/// Borrowed K/V of `len` consecutive positions `start..start + len` that share one block
/// (see [`PagedKvCache::read_runs`]). `k` and `v` hold `len * token_width` stored elements,
/// position-major (`[position][kv_head][dim]`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct KvRun<'a> {
    /// First sequence position in this run.
    pub start: usize,
    /// Number of consecutive positions in the run.
    pub len: usize,
    /// Borrowed stored keys for the run.
    pub k: SlotsRef<'a>,
    /// Borrowed stored values for the run.
    pub v: SlotsRef<'a>,
}

/// The sizes for which [`CacheManager::new`] would panic.
fn check_config(cfg: CacheConfig) -> Result<(), StorageError> {
    // One token id per slot, in one `Vec`.
    let token_bytes = (cfg.num_blocks as usize)
        .checked_mul(cfg.block_size as usize)
        .and_then(|n| n.checked_mul(4));
    let fits = token_bytes.is_some_and(|n| n <= isize::MAX as usize);
    if cfg.block_size == 0 || cfg.num_blocks == u32::MAX || !fits {
        let sizes = format!("{} blocks of {} slots", cfg.num_blocks, cfg.block_size);
        return Err(StorageError::Unsupported(sizes));
    }
    Ok(())
}

impl PagedKvCache<CpuKvStorage> {
    /// Creates a zeroed CPU `f32` cache matching `geom` and `cfg`.
    pub fn new_cpu(geom: &ModelGeometry, cfg: CacheConfig) -> Self {
        Self::with_storage(cfg, CpuKvStorage::new(geom, cfg.block_size, cfg.num_blocks))
            .expect("storage built for this config")
    }

    /// Host cache storing values in `format`. Sizes that overflow are errors; running out of memory aborts,
    /// as with any `Vec`.
    pub fn new_cpu_with_format(
        geom: &ModelGeometry,
        cfg: CacheConfig,
        format: StorageFormat,
    ) -> Result<Self, CacheError> {
        Self::new_cpu_with_options(geom, cfg, format, BlockOrder::default())
    }

    /// Host cache storing values in `format` with the specified [`BlockOrder`] (`Nhd` or `Hnd`).
    pub fn new_cpu_with_options(
        geom: &ModelGeometry,
        cfg: CacheConfig,
        format: StorageFormat,
        order: BlockOrder,
    ) -> Result<Self, CacheError> {
        check_config(cfg)?;
        let st = CpuKvStorage::try_with_options(geom, cfg.block_size, cfg.num_blocks, format, order)?;
        Self::with_storage(cfg, st)
    }

    /// Zero-copy views of the K/V of positions `range` of `seq` in `layer`, one [`KvRun`] per
    /// block the range touches, in position order. One block-table walk for the whole range
    /// (instead of one lookup per position, as [`Self::read`] does), and it works for every host
    /// format: the runs borrow the stored values without decoding.
    ///
    /// Every position in `range` must be below the sequence length. As with
    /// [`Self::read_range_into`], positions that were never written hold stale contents.
    pub fn read_runs(
        &self,
        seq: SeqId,
        layer: u32,
        range: std::ops::Range<usize>,
    ) -> Result<Vec<KvRun<'_>>, CacheError> {
        self.check_poison()?;
        if range.start > range.end {
            return Err(CacheError::Storage(StorageError::OutOfRange {
                what: "range start (after end)",
                value: range.start,
                limit: range.end,
            }));
        }
        let len = self.manager.len(seq)?;
        if range.end > len {
            return Err(CacheError::PositionOutOfRange {
                seq,
                pos: range.end - 1,
                len,
            });
        }
        let bs = self.manager.config().block_size as usize;
        let table = self.manager.block_table(seq)?;
        let mut runs = Vec::with_capacity(range.len().div_ceil(bs) + 1);
        let mut pos = range.start;
        while pos < range.end {
            let slot = pos % bs;
            let n = (bs - slot).min(range.end - pos);
            // Same error handling as `read`: a bad layer is an argument error, not a fault.
            let (k, v) = self
                .storage
                .read_slots_ref(table[pos / bs], slot as u32, layer, n)?;
            runs.push(KvRun {
                start: pos,
                len: n,
                k,
                v,
            });
            pos += n;
        }
        Ok(runs)
    }

    /// Zero-copy view of a position's K and V (host storage only).
    pub fn read(&self, seq: SeqId, pos: usize, layer: u32) -> Result<(&[f32], &[f32]), CacheError> {
        self.check_poison()?;
        let (block, slot) = self.manager.slot(seq, pos)?;
        Ok(self.storage.read(block, slot, layer)?)
    }
}

impl<S: KvStorage> PagedKvCache<S> {
    /// Combines a manager for `cfg` with `storage`. The storage must have the same block size
    /// and at least as many blocks as the manager.
    pub fn with_storage(cfg: CacheConfig, storage: S) -> Result<Self, CacheError> {
        check_config(cfg)?;
        let l = storage.layout();
        if l.block_size != cfg.block_size as usize || l.num_blocks < cfg.num_blocks as usize {
            return Err(CacheError::StorageMismatch {
                storage_block_size: l.block_size,
                storage_blocks: l.num_blocks,
                config_block_size: cfg.block_size as usize,
                config_blocks: cfg.num_blocks as usize,
            });
        }
        Ok(PagedKvCache {
            manager: CacheManager::new(cfg),
            storage: Arc::new(storage),
            poisoned: OnceLock::new(),
            host: None,
            swap: None,
            disk: None,
            registry: None,
        })
    }

    /// Binds the cache to one model identity ([`crate::identity`]), once and before the first sequence.
    /// From then on, use [`Self::create_sequence_as`]; raw namespaces at or above
    /// [`crate::identity::REGISTRY_NAMESPACE_BASE`] are refused so they cannot alias interned ones.
    /// The identity's layer count, `num_kv_heads * head_dim` and format name (up to the first `-`) must
    /// match the storage.
    pub fn set_identity(&mut self, model: ModelIdentity) -> Result<(), CacheError> {
        if self.registry.is_some() || self.manager.counters().sequences_created > 0 {
            return Err(CacheError::Identity(IdentityError::AlreadyInUse));
        }
        let l = self.storage.layout();
        let width = model.num_kv_heads as usize * model.head_dim as usize;
        if model.num_layers as usize != l.layers || width != l.width {
            return Err(CacheError::Identity(IdentityError::GeometryMismatch(format!(
                "identity has {} layers x width {width}, storage has {} x {}",
                model.num_layers, l.layers, l.width
            ))));
        }
        let format = self.storage.format().to_string();
        if model.kv_format != format && !model.kv_format.starts_with(&format!("{format}-")) {
            return Err(CacheError::Identity(IdentityError::GeometryMismatch(format!(
                "identity has {} K/V, storage holds {format}",
                model.kv_format
            ))));
        }
        self.registry = Some(NamespaceRegistry::new(model));
        Ok(())
    }

    /// Returns the bound model identity registry, if configured.
    pub fn identity(&self) -> Option<&NamespaceRegistry> {
        self.registry.as_ref()
    }

    /// Admits a sequence for a request identity: KV is shared only with requests whose
    /// [`RequestIdentity`] is equal. Requires [`Self::set_identity`].
    pub fn create_sequence_as(
        &mut self,
        req: &RequestIdentity,
        prompt: &[u32],
    ) -> Result<Admission, CacheError> {
        let reg = self
            .registry
            .as_mut()
            .ok_or(CacheError::Identity(IdentityError::ModelMismatch))?;
        let ns = reg.namespace(req).map_err(CacheError::Identity)?;
        self.admit(ns, prompt)
    }

    /// Returns read-only access to sequence and block metadata.
    pub fn manager(&self) -> &CacheManager {
        &self.manager
    }
    /// Returns read-only access to the storage backend.
    pub fn storage(&self) -> &S {
        &self.storage
    }
    /// Exclusive mutable access to the storage backend (safe when no worker holds an `Arc` clone).
    #[inline]
    pub(crate) fn storage_mut(&mut self) -> &mut S {
        Arc::get_mut(&mut self.storage).expect("no concurrent worker holds storage")
    }
    /// The fatal storage error that poisoned this cache, if any.
    pub fn poison(&self) -> Option<&StorageError> {
        self.poisoned.get()
    }

    pub(crate) fn check_poison(&self) -> Result<(), CacheError> {
        match self.poisoned.get() {
            Some(e) => Err(CacheError::Poisoned(e.clone())),
            None => Ok(()),
        }
    }

    fn set_poison(&self, e: &StorageError) {
        // Keep the first cause if several operations fail.
        let _ = self.poisoned.set(e.clone());
    }

    /// Maps a storage result; a fatal error poisons the cache.
    pub(crate) fn storage_result<T>(&self, r: Result<T, StorageError>) -> Result<T, CacheError> {
        r.map_err(|e| {
            if e.is_fatal() {
                self.set_poison(&e);
            }
            CacheError::Storage(e)
        })
    }

    /// `start + n` positions, rejecting arithmetic overflow as an out-of-range position.
    fn range_end(&self, seq: SeqId, start: usize, n: usize) -> Result<usize, CacheError> {
        start.checked_add(n).ok_or(CacheError::PositionOutOfRange {
            seq,
            pos: start,
            len: self.manager.len(seq).unwrap_or(0),
        })
    }

    /// Admits a sequence in a raw `namespace` (see [`CacheConfig`]). With a host tier, evicted
    /// blocks are offloaded and further prefix blocks restored from the tier; `cached_tokens`
    /// then counts both primary hits and restored tokens.
    pub fn create_sequence(&mut self, namespace: u64, prompt: &[u32]) -> Result<Admission, CacheError> {
        if self.registry.is_some() && namespace >= REGISTRY_NAMESPACE_BASE {
            return Err(CacheError::Identity(IdentityError::ReservedNamespace(namespace)));
        }
        self.admit(namespace, prompt)
    }

    fn admit(&mut self, namespace: u64, prompt: &[u32]) -> Result<Admission, CacheError> {
        self.check_poison()?;
        let mut adm = self.manager.create_sequence(namespace, prompt)?;
        self.offload_evicted(Some((adm.seq, namespace)))?;
        adm.cached_tokens += self.restore_from_host(&adm, namespace)?;
        adm.cached_tokens += self.restore_from_disk(adm.seq, namespace)?;
        adm.cached_tokens += self.copy_start_of_block(adm.seq)?;
        Ok(adm)
    }

    /// Whole blocks are shared. Of a cached block that begins like the next uncomputed block of
    /// `seq` and then diverges, copies the longest common leading slots into `seq`'s own block.
    fn copy_start_of_block(&mut self, seq: SeqId) -> Result<usize, CacheError> {
        let Some(c) = self.manager.start_of_next_block(seq)? else {
            return Ok(0);
        };
        if let Err(e) = self.storage_mut().copy_block(c) {
            self.set_poison(&e);
            return Err(CacheError::Storage(e));
        }
        self.manager.adopt_start(seq, c.slots)?;
        Ok(c.slots as usize)
    }

    /// Reserves slots for `tokens` and performs any copy-on-write block copies in storage.
    ///
    /// The manager's capacity check runs before anything changes, so `OutOfBlocks` leaves the
    /// cache untouched. A copy failure happens after the block table was updated and therefore
    /// poisons the cache, whether or not the storage reports it as fatal.
    pub fn append_tokens(&mut self, seq: SeqId, tokens: &[u32]) -> Result<(), CacheError> {
        self.check_poison()?;
        let copies = self.manager.append_tokens(seq, tokens)?;
        // Evicted blocks may be copy targets: offload their old contents first.
        self.offload_evicted(None)?;
        for c in copies {
            if let Err(e) = self.storage_mut().copy_block(c) {
                self.set_poison(&e);
                return Err(CacheError::Storage(e));
            }
        }
        Ok(())
    }

    /// Writes KV for position `pos` in `layer`. Fails if the position is already computed.
    pub fn write(
        &mut self,
        seq: SeqId,
        pos: usize,
        layer: u32,
        k: &[f32],
        v: &[f32],
    ) -> Result<(), CacheError> {
        self.write_range(seq, pos, layer, k, v)
    }

    /// Writes KV for consecutive positions `start..start + n` of one layer, where
    /// `n = k.len() / token_width`. Positions may span blocks; each block's part is one
    /// storage write. All positions must be writable (not yet computed).
    pub fn write_range(
        &mut self,
        seq: SeqId,
        start: usize,
        layer: u32,
        k: &[f32],
        v: &[f32],
    ) -> Result<(), CacheError> {
        self.check_poison()?;
        let w = self.storage.token_width();
        if w == 0 || k.is_empty() || !k.len().is_multiple_of(w) || v.len() != k.len() {
            let r = Err(StorageError::ShapeMismatch {
                what: "k/v buffers",
                expected: w,
                got: k.len(),
            });
            return self.storage_result(r);
        }
        let n = k.len() / w;
        let end = self.range_end(seq, start, n)?;
        // Validate every position, the layer and every value before writing any of them.
        self.manager.writable_slot(seq, start)?;
        self.manager.writable_slot(seq, end - 1)?;
        if layer as usize >= self.storage.layout().layers {
            return Err(CacheError::Storage(StorageError::OutOfRange {
                what: "layer",
                value: layer as usize,
                limit: self.storage.layout().layers,
            }));
        }
        format::check_kv(self.storage.format(), k, v)?;
        let bs = self.manager.config().block_size as usize;
        let mut pos = start;
        while pos < end {
            let (block, slot) = self.manager.writable_slot(seq, pos)?;
            let run = (bs - slot as usize).min(end - pos);
            let (a, b) = ((pos - start) * w, (pos - start + run) * w);
            let r = self
                .storage_mut()
                .write_slots_prechecked(block, slot, layer, &k[a..b], &v[a..b]);
            self.storage_result(r)?;
            pos += run;
        }
        Ok(())
    }

    /// Copies K and V of position `pos` in `layer` into the caller's buffers
    /// (a device-to-host transfer for device backends).
    pub fn read_into(
        &self,
        seq: SeqId,
        pos: usize,
        layer: u32,
        k_out: &mut [f32],
        v_out: &mut [f32],
    ) -> Result<(), CacheError> {
        self.check_poison()?;
        let (block, slot) = self.manager.slot(seq, pos)?;
        let r = self.storage.read_slots_into(block, slot, layer, k_out, v_out);
        self.storage_result(r)
    }

    /// Gathers K and V of consecutive positions `start..start + n` of one layer into the caller's
    /// buffers, where `n = k_out.len() / token_width`, in position order (the layout a dense
    /// attention kernel expects). Positions may span blocks; each block's part is one storage
    /// read (a device-to-host transfer for device backends). Every position must be below the
    /// sequence length; reading a position that was never written returns stale slot contents.
    pub fn read_range_into(
        &self,
        seq: SeqId,
        start: usize,
        layer: u32,
        k_out: &mut [f32],
        v_out: &mut [f32],
    ) -> Result<(), CacheError> {
        self.check_poison()?;
        let w = self.storage.token_width();
        if w == 0 || k_out.is_empty() || !k_out.len().is_multiple_of(w) || v_out.len() != k_out.len() {
            return Err(CacheError::Storage(StorageError::ShapeMismatch {
                what: "k/v buffers",
                expected: w,
                got: k_out.len(),
            }));
        }
        let n = k_out.len() / w;
        let end = self.range_end(seq, start, n)?;
        self.manager.slot(seq, end - 1)?;
        let bs = self.manager.config().block_size as usize;
        let mut pos = start;
        while pos < end {
            let (block, slot) = self.manager.slot(seq, pos)?;
            let run = (bs - slot as usize).min(end - pos);
            let (a, b) = ((pos - start) * w, (pos - start + run) * w);
            let r = self
                .storage
                .read_slots_into(block, slot, layer, &mut k_out[a..b], &mut v_out[a..b]);
            self.storage_result(r)?;
            pos += run;
        }
        Ok(())
    }

    /// Records that K/V for the leading `computed` tokens has been written.
    pub fn mark_computed(&mut self, seq: SeqId, computed: usize) -> Result<(), CacheError> {
        self.check_poison()?;
        self.manager.mark_computed(seq, computed)
    }

    /// Forks a fully computed sequence, sharing its blocks until a later write needs a copy.
    pub fn fork(&mut self, seq: SeqId) -> Result<SeqId, CacheError> {
        self.check_poison()?;
        self.manager.fork(seq)
    }

    /// Forks `seq` at any computed prefix length `prefix_len <= computed`.
    pub fn fork_at(&mut self, seq: SeqId, prefix_len: usize) -> Result<SeqId, CacheError> {
        self.check_poison()?;
        self.manager.fork_at(seq, prefix_len)
    }

    /// Truncates `seq` to `new_len` tokens (see [`CacheManager::truncate`]).
    pub fn truncate(&mut self, seq: SeqId, new_len: usize) -> Result<(), CacheError> {
        self.check_poison()?;
        self.manager.truncate(seq, new_len)
    }

    /// Rolls back `drop_tokens` tokens from `seq` (see [`CacheManager::rollback`]).
    pub fn rollback(&mut self, seq: SeqId, drop_tokens: usize) -> Result<usize, CacheError> {
        self.check_poison()?;
        self.manager.rollback(seq, drop_tokens)
    }

    /// Pins a cached prefix so eviction cannot drop it until [`Self::unpin_prefix`].
    pub fn pin_prefix(
        &mut self,
        namespace: u64,
        prompt: &[u32],
    ) -> Result<(crate::manager::PinId, usize), CacheError> {
        self.check_poison()?;
        self.manager.pin_prefix(namespace, prompt)
    }

    /// Releases a previously created prefix pin.
    pub fn unpin_prefix(&mut self, pin: crate::manager::PinId) -> Result<(), CacheError> {
        self.check_poison()?;
        self.manager.unpin_prefix(pin)
    }

    /// Sets the active eviction policy on the underlying block pool.
    pub fn set_eviction_policy(&mut self, policy: crate::pool::EvictionPolicy) {
        self.manager.set_eviction_policy(policy);
    }

    /// Reclaims unreachable cached free blocks whose non-root parent was evicted.
    pub fn reclaim_orphans(&mut self) -> u32 {
        self.manager.reclaim_orphans()
    }

    /// StreamingLLM compaction retaining `sink_blocks` and trailing `window_blocks`.
    pub fn compact_sliding_window(
        &mut self,
        seq: SeqId,
        sink_blocks: usize,
        window_blocks: usize,
    ) -> Result<usize, CacheError> {
        self.check_poison()?;
        self.manager
            .compact_sliding_window(seq, sink_blocks, window_blocks)
    }

    /// H2O / SnapKV attention-score-guided compaction retaining `sink_blocks`, top `heavy_blocks`
    /// middle blocks ranked by `block_scores`, and trailing `window_blocks`.
    pub fn compact_heavy_hitter(
        &mut self,
        seq: SeqId,
        sink_blocks: usize,
        heavy_blocks: usize,
        window_blocks: usize,
        block_scores: &[f32],
    ) -> Result<usize, CacheError> {
        self.check_poison()?;
        self.manager
            .compact_heavy_hitter(seq, sink_blocks, heavy_blocks, window_blocks, block_scores)
    }

    /// Releases the sequence and decrements its references to physical blocks.
    pub fn release(&mut self, seq: SeqId) -> Result<(), CacheError> {
        self.check_poison()?;
        self.manager.release(seq)?;
        if let Some(d) = self.disk.as_mut() {
            d.released(seq);
        }
        Ok(())
    }

    /// Drops cached content from free primary blocks, the host tier, and the disk tier.
    pub fn clear_prefix_cache(&mut self) -> u32 {
        if let Some(h) = self.host.as_mut() {
            h.clear();
        }
        if let Some(d) = self.disk.as_mut() {
            d.clear();
        }
        self.manager.clear_prefix_cache()
    }

    /// Waits for queued storage work; a fatal error poisons the cache.
    pub fn synchronize(&mut self) -> Result<(), CacheError> {
        self.check_poison()?;
        let r = self.storage.synchronize();
        self.storage_result(r)
    }
}

#[cfg(feature = "cuda-api")]
impl PagedKvCache<cuda::CudaKvStorage> {
    /// Prepares positions `start .. start + n` of `seq` for an in-place write by a caller's device
    /// kernel (for example the f16/int8 write kernels of `kvx-paged-attention`): checks that every
    /// position may be written ([`Self::append_tokens`] already copied a shared tail block), then
    /// returns the sequence's block table (block indices, position order) and the storage.
    /// The caller must write only positions `start .. start + n` through that table, on
    /// [`cuda::CudaKvStorage::stream`].
    pub fn device_write_target(
        &mut self,
        seq: SeqId,
        start: usize,
        n: usize,
    ) -> Result<(Vec<u32>, &mut cuda::CudaKvStorage), CacheError> {
        self.check_poison()?;
        if n == 0 {
            return Err(CacheError::Storage(StorageError::ShapeMismatch {
                what: "device write length",
                expected: 1,
                got: 0,
            }));
        }
        let end = self.range_end(seq, start, n)?;
        let bs = self.manager.config().block_size as usize;
        let mut pos = start;
        while pos < end {
            let (_, slot) = self.manager.writable_slot(seq, pos)?;
            pos += (bs - slot as usize).min(end - pos);
        }
        let table = self.manager.block_table(seq)?.iter().map(|b| b.index()).collect();
        Ok((table, self.storage_mut()))
    }

    /// Batched form of [`Self::device_write_target`] for one decode step: checks every
    /// `(seq, pos)` exactly as that method does (slot reserved, position not yet computed, block
    /// writable: copy-on-write already happened in [`Self::append_tokens`]) and returns the
    /// storage. The caller must write only those positions (through the sequences' block
    /// tables, e.g. one `kvx-paged-attention` batch plan), on [`cuda::CudaKvStorage::stream`].
    /// The checks take O(writes log writes), so a runtime can call this once per layer.
    pub fn device_batch_write_target(
        &mut self,
        writes: &[(SeqId, usize)],
    ) -> Result<&mut cuda::CudaKvStorage, CacheError> {
        self.check_poison()?;
        let mut slots = Vec::with_capacity(writes.len());
        for &(seq, pos) in writes {
            let (b, off) = self.manager.exclusive_writable_slot(seq, pos)?;
            slots.push(((b.index(), off), seq, pos));
        }
        // Two writes to one physical slot would race in the batched kernel.
        slots.sort_unstable_by_key(|s| s.0);
        if let Some(w) = slots.windows(2).find(|w| w[0].0 == w[1].0) {
            return Err(CacheError::ReadOnlyPosition {
                seq: w[1].1,
                pos: w[1].2,
            });
        }
        Ok(self.storage_mut())
    }

    /// Validates that positions `start..start + n` of `seq` are exclusively writable (not
    /// computed or shared), then passes `(block_table, DevicePoolMut)` to `write_fn` so a
    /// CUDA kernel (such as `kvx_paged_attention::PagedAttention::write_kv`) can quantize
    /// and write K/V directly into an F16/Int8 device pool on the cache's stream.
    pub fn write_device_with(
        &mut self,
        seq: SeqId,
        start: usize,
        n: usize,
        layer: u32,
        write_fn: impl FnOnce(&[BlockId], cuda::DevicePoolMut<'_>) -> Result<(), StorageError>,
    ) -> Result<(), CacheError> {
        self.check_poison()?;
        if n == 0 {
            return Err(CacheError::Storage(StorageError::ShapeMismatch {
                what: "k/v device write positions",
                expected: 1,
                got: 0,
            }));
        }
        let layers = self.storage.layout().layers;
        if layer as usize >= layers {
            return Err(CacheError::Storage(StorageError::OutOfRange {
                what: "layer",
                value: layer as usize,
                limit: layers,
            }));
        }
        let end = self.range_end(seq, start, n)?;
        self.manager.writable_slot(seq, start)?;
        self.manager.writable_slot(seq, end - 1)?;
        let table: Vec<BlockId> = self.manager.block_table(seq)?.to_vec();
        let r = write_fn(&table, self.storage_mut().device_pool_mut());
        self.storage_result(r)
    }

    /// Device-to-device version of [`PagedKvCache::write_range`]: K/V for positions
    /// `start..start + n` of one layer come from device buffers (`n = k.len() / token_width`).
    /// Copies are queued on the storage's stream; nothing crosses PCIe.
    pub fn write_range_device(
        &mut self,
        seq: SeqId,
        start: usize,
        layer: u32,
        k: &cudarc::driver::CudaView<'_, f32>,
        v: &cudarc::driver::CudaView<'_, f32>,
    ) -> Result<(), CacheError> {
        self.check_poison()?;
        let w = self.storage.token_width();
        if w == 0 || k.is_empty() || !k.len().is_multiple_of(w) || v.len() != k.len() {
            let r = Err(StorageError::ShapeMismatch {
                what: "k/v device buffers",
                expected: w,
                got: k.len(),
            });
            return self.storage_result(r);
        }
        let n = k.len() / w;
        let end = self.range_end(seq, start, n)?;
        self.manager.writable_slot(seq, start)?;
        self.manager.writable_slot(seq, end - 1)?;
        let bs = self.manager.config().block_size as usize;
        let mut pos = start;
        while pos < end {
            let (block, slot) = self.manager.writable_slot(seq, pos)?;
            let run = (bs - slot as usize).min(end - pos);
            let (a, b) = ((pos - start) * w, (pos - start + run) * w);
            let (ks, vs) = (k.slice(a..b), v.slice(a..b));
            let r = self
                .storage_mut()
                .write_slots_from_device(block, slot, layer, &ks, &vs);
            self.storage_result(r)?;
            pos += run;
        }
        Ok(())
    }

    /// Device-to-device version of [`PagedKvCache::read_range_into`]: gathers K/V of positions
    /// `start..start + n` of one layer, in position order, into device buffers. Copies are
    /// queued on the storage's stream (one per block run); nothing crosses PCIe.
    pub fn gather_range_device(
        &mut self,
        seq: SeqId,
        start: usize,
        layer: u32,
        k_out: &mut cudarc::driver::CudaViewMut<'_, f32>,
        v_out: &mut cudarc::driver::CudaViewMut<'_, f32>,
    ) -> Result<(), CacheError> {
        self.check_poison()?;
        let w = self.storage.token_width();
        if w == 0 || k_out.is_empty() || !k_out.len().is_multiple_of(w) || v_out.len() != k_out.len() {
            return Err(CacheError::Storage(StorageError::ShapeMismatch {
                what: "k/v device buffers",
                expected: w,
                got: k_out.len(),
            }));
        }
        let n = k_out.len() / w;
        let end = self.range_end(seq, start, n)?;
        self.manager.slot(seq, end - 1)?;
        let bs = self.manager.config().block_size as usize;
        let mut pos = start;
        while pos < end {
            let (block, slot) = self.manager.slot(seq, pos)?;
            let run = (bs - slot as usize).min(end - pos);
            let (a, b) = ((pos - start) * w, (pos - start + run) * w);
            let mut ks = k_out.slice_mut(a..b);
            let mut vs = v_out.slice_mut(a..b);
            let r = self
                .storage_mut()
                .read_slots_to_device(block, slot, layer, &mut ks, &mut vs);
            self.storage_result(r)?;
            pos += run;
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Host storage that can be told to fail copies (fatally or not) or reads (fatally).
    #[derive(Debug)]
    struct FlakyStorage {
        inner: CpuKvStorage,
        fail_copies: bool,
        /// Copy failures are reported as a non-fatal argument error instead of a device error.
        copy_error_non_fatal: bool,
        fail_reads: bool,
    }

    impl FlakyStorage {
        fn new(g: &ModelGeometry) -> Self {
            FlakyStorage {
                inner: CpuKvStorage::new(g, 4, 8),
                fail_copies: false,
                copy_error_non_fatal: false,
                fail_reads: false,
            }
        }
    }

    impl KvStorage for FlakyStorage {
        fn layout(&self) -> &BlockLayout {
            self.inner.layout()
        }
        fn residency(&self) -> Residency {
            Residency::Host
        }
        fn write_slots(
            &mut self,
            b: BlockId,
            s: u32,
            l: u32,
            k: &[f32],
            v: &[f32],
        ) -> Result<(), StorageError> {
            self.inner.write_slots(b, s, l, k, v)
        }
        fn read_slots_into(
            &self,
            b: BlockId,
            s: u32,
            l: u32,
            k: &mut [f32],
            v: &mut [f32],
        ) -> Result<(), StorageError> {
            if self.fail_reads {
                return Err(StorageError::Device("injected read failure".into()));
            }
            self.inner.read_slots_into(b, s, l, k, v)
        }
        fn copy_block(&mut self, c: BlockCopy) -> Result<(), StorageError> {
            if self.fail_copies {
                if self.copy_error_non_fatal {
                    return Err(StorageError::OutOfRange {
                        what: "injected non-fatal copy failure",
                        value: 0,
                        limit: 0,
                    });
                }
                return Err(StorageError::Device("injected copy failure".into()));
            }
            self.inner.copy_block(c)
        }
    }

    fn cfg() -> CacheConfig {
        CacheConfig {
            block_size: 4,
            num_blocks: 8,
            enable_prefix_caching: false,
        }
    }

    #[test]
    fn fatal_copy_error_poisons_cache() {
        let g = ModelGeometry::preset("tiny").unwrap();
        let mut storage = FlakyStorage::new(&g);
        storage.fail_copies = true;
        let mut c = PagedKvCache::with_storage(cfg(), storage).unwrap();
        let a = c.create_sequence(0, &[1, 2]).unwrap();
        let w = c.storage().token_width();
        c.write_range(a.seq, 0, 0, &vec![1.0; 2 * w], &vec![2.0; 2 * w])
            .unwrap();
        c.mark_computed(a.seq, 2).unwrap();
        let b = c.fork(a.seq).unwrap();
        // Appending to the fork needs a COW copy of the shared partial tail; it fails.
        assert!(matches!(
            c.append_tokens(b, &[3]),
            Err(CacheError::Storage(StorageError::Device(_)))
        ));
        assert!(c.poison().is_some());
        assert!(matches!(c.create_sequence(0, &[9]), Err(CacheError::Poisoned(_))));
        let (mut k, mut v) = (vec![0.0; w], vec![0.0; w]);
        assert!(matches!(
            c.read_into(a.seq, 0, 0, &mut k, &mut v),
            Err(CacheError::Poisoned(_))
        ));
        c.manager().check_invariants().unwrap(); // metadata itself stays consistent
    }

    /// Regression (audit L2): a *non-fatal* copy error after the manager re-pointed the block
    /// table used to leave the cache unpoisoned, with the fork's tail on an uncopied block.
    #[test]
    fn non_fatal_copy_error_after_metadata_change_still_poisons() {
        let g = ModelGeometry::preset("tiny").unwrap();
        let mut storage = FlakyStorage::new(&g);
        storage.fail_copies = true;
        storage.copy_error_non_fatal = true;
        let mut c = PagedKvCache::with_storage(cfg(), storage).unwrap();
        let a = c.create_sequence(0, &[1, 2]).unwrap();
        let w = c.storage().token_width();
        c.write_range(a.seq, 0, 0, &vec![1.0; 2 * w], &vec![2.0; 2 * w])
            .unwrap();
        c.mark_computed(a.seq, 2).unwrap();
        let b = c.fork(a.seq).unwrap();
        let r = c.append_tokens(b, &[3]);
        assert!(matches!(
            r,
            Err(CacheError::Storage(StorageError::OutOfRange { .. }))
        ));
        assert!(
            c.poison().is_some(),
            "copy failure after metadata change must poison"
        );
        let (mut k, mut v) = (vec![0.0; w], vec![0.0; w]);
        assert!(matches!(
            c.read_into(b, 0, 0, &mut k, &mut v),
            Err(CacheError::Poisoned(_))
        ));
        c.manager().check_invariants().unwrap();
    }

    /// A fatal error on a read path (`&self`) poisons the cache too.
    #[test]
    fn fatal_read_error_poisons_cache() {
        let g = ModelGeometry::preset("tiny").unwrap();
        let mut c = PagedKvCache::with_storage(cfg(), FlakyStorage::new(&g)).unwrap();
        let a = c.create_sequence(0, &[1, 2, 3, 4, 5]).unwrap();
        let w = c.storage().token_width();
        c.write_range(a.seq, 0, 0, &vec![1.0; 5 * w], &vec![2.0; 5 * w])
            .unwrap();
        let (mut k, mut v) = (vec![0.0; 5 * w], vec![0.0; 5 * w]);
        c.read_range_into(a.seq, 0, 0, &mut k, &mut v).unwrap();
        assert!(c.poison().is_none());
        // The same calls against storage whose reads fail with a device error.
        let mut s2 = FlakyStorage::new(&g);
        s2.fail_reads = true;
        let mut c2 = PagedKvCache::with_storage(cfg(), s2).unwrap();
        let a2 = c2.create_sequence(0, &[1, 2]).unwrap();
        let (mut k1, mut v1) = (vec![0.0; w], vec![0.0; w]);
        assert!(matches!(
            c2.read_into(a2.seq, 0, 0, &mut k1, &mut v1),
            Err(CacheError::Storage(StorageError::Device(_)))
        ));
        assert!(c2.poison().is_some(), "fatal read error must poison");
        assert!(matches!(
            c2.read_range_into(a2.seq, 0, 0, &mut k1, &mut v1),
            Err(CacheError::Poisoned(_))
        ));
        assert!(matches!(
            c2.create_sequence(0, &[7]),
            Err(CacheError::Poisoned(_))
        ));
    }

    /// Regression: `start + n` used to be computed unchecked. In release builds
    /// `read_range_into(seq, usize::MAX, ..)` wrapped around, skipped its loop and returned
    /// `Ok(())` with the caller's buffers untouched; debug builds panicked.
    #[test]
    fn huge_start_positions_are_errors_not_overflow() {
        let g = ModelGeometry::preset("tiny").unwrap();
        let mut c = PagedKvCache::new_cpu(&g, cfg());
        let a = c.create_sequence(0, &[1, 2]).unwrap();
        let w = c.storage().token_width();
        let (k, v) = (vec![0.0; 2 * w], vec![0.0; 2 * w]);
        assert!(matches!(
            c.write_range(a.seq, usize::MAX, 0, &k, &v),
            Err(CacheError::PositionOutOfRange { .. })
        ));
        let (mut ko, mut vo) = (vec![0.0; 2 * w], vec![0.0; 2 * w]);
        assert!(matches!(
            c.read_range_into(a.seq, usize::MAX, 0, &mut ko, &mut vo),
            Err(CacheError::PositionOutOfRange { .. })
        ));
        assert!(c.poison().is_none());
    }

    #[test]
    fn read_range_spans_blocks_and_matches_per_position_reads() {
        let g = ModelGeometry::preset("tiny").unwrap();
        let mut c = PagedKvCache::new_cpu(&g, cfg());
        let prompt: Vec<u32> = (0..11).collect(); // 3 blocks of 4, last one partial
        let a = c.create_sequence(0, &prompt).unwrap();
        let w = c.storage().token_width();
        let k: Vec<f32> = (0..11 * w).map(|i| i as f32).collect();
        let v: Vec<f32> = k.iter().map(|x| -x).collect();
        c.write_range(a.seq, 0, 1, &k, &v).unwrap();
        // Unaligned window crossing two block boundaries.
        let (mut ko, mut vo) = (vec![0.0; 8 * w], vec![0.0; 8 * w]);
        c.read_range_into(a.seq, 2, 1, &mut ko, &mut vo).unwrap();
        assert_eq!(ko, k[2 * w..10 * w]);
        assert_eq!(vo, v[2 * w..10 * w]);
        let (mut k1, mut v1) = (vec![0.0; w], vec![0.0; w]);
        c.read_into(a.seq, 9, 1, &mut k1, &mut v1).unwrap();
        assert_eq!(k1, k[9 * w..10 * w]);
        // Past the end and bad shapes are errors, and do not poison.
        let (mut kb, mut vb) = (vec![0.0; 2 * w], vec![0.0; 2 * w]);
        assert!(c.read_range_into(a.seq, 10, 1, &mut kb, &mut vb).is_err());
        assert!(matches!(
            c.read_range_into(a.seq, 0, 1, &mut [0.0; 3], &mut [0.0; 3]),
            Err(CacheError::Storage(StorageError::ShapeMismatch { .. }))
        ));
        assert!(c.read_range_into(a.seq, 0, 99, &mut k1, &mut v1).is_err());
        assert!(c.poison().is_none());
    }

    #[test]
    fn argument_errors_do_not_poison() {
        let g = ModelGeometry::preset("tiny").unwrap();
        let mut c = PagedKvCache::new_cpu(&g, cfg());
        let a = c.create_sequence(0, &[1, 2]).unwrap();
        assert!(matches!(
            c.write_range(a.seq, 0, 0, &[1.0; 3], &[1.0; 3]),
            Err(CacheError::Storage(StorageError::ShapeMismatch { .. }))
        ));
        let w = c.storage().token_width();
        assert!(matches!(
            c.write(a.seq, 0, 99, &vec![0.0; w], &vec![0.0; w]),
            Err(CacheError::Storage(StorageError::OutOfRange {
                what: "layer",
                ..
            }))
        ));
        assert!(c.poison().is_none());
        c.write(a.seq, 0, 0, &vec![0.0; w], &vec![0.0; w]).unwrap();
    }

    #[test]
    fn write_range_spans_blocks_and_validates_first() {
        let g = ModelGeometry::preset("tiny").unwrap();
        let mut c = PagedKvCache::new_cpu(&g, cfg());
        let a = c.create_sequence(0, &(0..10).collect::<Vec<_>>()).unwrap();
        let w = c.storage().token_width();
        let k: Vec<f32> = (0..10 * w).map(|i| i as f32).collect();
        let v: Vec<f32> = k.iter().map(|x| -x).collect();
        c.write_range(a.seq, 0, 1, &k, &v).unwrap();
        for p in 0..10 {
            let (rk, rv) = c.read(a.seq, p, 1).unwrap();
            assert_eq!(rk, &k[p * w..(p + 1) * w]);
            assert_eq!(rv, &v[p * w..(p + 1) * w]);
        }
        // Range past the end is rejected before anything is written.
        c.mark_computed(a.seq, 0).unwrap();
        assert!(c
            .write_range(a.seq, 8, 0, &vec![7.0; 3 * w], &vec![7.0; 3 * w])
            .is_err());
        assert_eq!(c.read(a.seq, 8, 0).unwrap().0, &vec![0.0; w][..]);
    }

    /// Prompts that diverge inside a block copy the longest common leading slots from the best
    /// cached sibling within the namespace, across both `Nhd` and `Hnd` orders.
    #[test]
    fn the_start_of_a_block_is_copied() {
        let g = ModelGeometry::preset("tiny").unwrap();
        let on = CacheConfig {
            num_blocks: 16,
            enable_prefix_caching: true,
            ..cfg()
        };
        for order in [BlockOrder::Nhd, BlockOrder::Hnd] {
            let mut c = PagedKvCache::new_cpu_with_options(&g, on, StorageFormat::F32, order).unwrap();
            let w = c.storage().token_width();
            let fill = |c: &mut PagedKvCache, seq, x: f32| {
                let (from, n) = (c.manager().computed(seq).unwrap(), c.manager().len(seq).unwrap());
                for (p, l) in (from..n).flat_map(|p| (0..g.num_layers).map(move |l| (p, l))) {
                    c.write(seq, p, l, &vec![x; w], &vec![-x; w]).unwrap();
                }
                c.mark_computed(seq, n).unwrap();
            };
            let read = |c: &PagedKvCache, seq, p| {
                let (mut k, mut v) = (vec![0.0; w], vec![0.0; w]);
                c.read_into(seq, p, g.num_layers - 1, &mut k, &mut v).unwrap();
                assert_eq!(k[0], -v[w - 1]);
                k[0]
            };
            let a = c.create_sequence(0, &[1, 2, 3, 4, 5, 6, 7, 8]).unwrap().seq;
            fill(&mut c, a, 1.0);
            let b = c.create_sequence(0, &[1, 2, 3, 4, 5, 9, 9, 9]).unwrap();
            assert_eq!(b.cached_tokens, 5);
            fill(&mut c, b.seq, 2.0);
            c.release(a).unwrap(); // its blocks are cached and free
            let d = c.create_sequence(0, &[1, 2, 3, 4, 5, 6, 7]).unwrap();
            assert_eq!(d.cached_tokens, 7);
            fill(&mut c, d.seq, 3.0);
            let of = |c: &PagedKvCache, s, n| (0..n).map(|p| read(c, s, p)).collect::<Vec<_>>();
            assert_eq!(of(&c, b.seq, 8), [1.0, 1.0, 1.0, 1.0, 1.0, 2.0, 2.0, 2.0]);
            assert_eq!(of(&c, d.seq, 7), [1.0; 7]);
            assert_eq!(c.manager().counters().partial_hit_tokens, 1 + 3);
            c.manager().check_invariants().unwrap();
            // Another namespace or another first token: nothing.
            assert_eq!(c.create_sequence(1, &[1, 2, 3]).unwrap().cached_tokens, 0);
            assert_eq!(c.create_sequence(0, &[2, 2, 3]).unwrap().cached_tokens, 0);
            // A copy can be written on: the block it came from stays intact.
            c.append_tokens(d.seq, &[70]).unwrap();
            fill(&mut c, d.seq, 4.0);
            let again = c.create_sequence(0, &[1, 2, 3, 4, 5, 6, 7, 8]).unwrap();
            assert_eq!(of(&c, again.seq, 8), [1.0; 8]);
            assert_eq!(read(&c, d.seq, 7), 4.0);
        }
    }

    #[test]
    fn with_storage_rejects_mismatched_shape() {
        let g = ModelGeometry::preset("tiny").unwrap();
        assert!(matches!(
            PagedKvCache::with_storage(cfg(), CpuKvStorage::new(&g, 4, 4)),
            Err(CacheError::StorageMismatch { .. })
        ));
        assert!(matches!(
            PagedKvCache::with_storage(cfg(), CpuKvStorage::new(&g, 8, 8)),
            Err(CacheError::StorageMismatch { .. })
        ));
    }

    #[test]
    fn layout_rejects_bad_arguments() {
        let g = ModelGeometry::preset("tiny").unwrap();
        let l = BlockLayout::new(&g, 4, 3);
        let pool = crate::pool::BlockPool::new(4, 4);
        let id = |i| pool.id_of(i);
        let w = l.width;
        assert!(l.slot_range(id(3), 0, 0, w, w).is_err(), "block out of range");
        assert!(
            l.slot_range(id(0), 3, 0, 2 * w, 2 * w).is_err(),
            "slot range past block end"
        );
        assert!(l.slot_range(id(0), 0, 2, w, w).is_err(), "layer out of range");
        assert!(
            l.slot_range(id(0), 0, 0, w, w + 1).is_err(),
            "k/v length mismatch"
        );
        assert!(l.slot_range(id(0), 0, 0, 0, 0).is_err(), "empty buffers");
        assert!(l.slot_range(id(0), 0, 0, 4 * w, 4 * w).is_ok());
        let big = BlockLayout {
            width: usize::MAX / 2,
            layers: 4,
            block_size: 16,
            num_blocks: 8,
        };
        assert_eq!(big.total_bytes(), Err(StorageError::SizeOverflow));
    }
}
