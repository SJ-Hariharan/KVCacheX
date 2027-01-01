//! Host-memory storage: `f32`, `f16`, `bf16`, `fp8-e4m3`, `int8`, or packed `int4`,
//! in either `Nhd` (`[slot][kv_head][head_dim]`) or `Hnd` (`[kv_head][slot][head_dim]`)
//! within each `(block, layer, K|V)` plane.

use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Mutex;

use super::format::{self, StorageFormat};
use super::{BlockLayout, BlockSource, KvStorage, Residency, StorageError};
use crate::geometry::ModelGeometry;
use crate::manager::BlockCopy;
use crate::pool::BlockId;

/// Ordering of slots and KV heads inside each `(block, layer, K|V)` plane.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub enum BlockOrder {
    /// `[block][layer][K|V][slot][kv_head][head_dim]` (classic contiguous-slot order).
    #[default]
    Nhd,
    /// `[block][layer][K|V][kv_head][slot][head_dim]` (contiguous per-head slots for fast CPU/SIMD attention).
    Hnd,
}

impl BlockOrder {
    /// Compact numeric tag used in persistent disk manifests.
    pub const fn tag(self) -> u8 {
        match self {
            BlockOrder::Nhd => 0,
            BlockOrder::Hnd => 1,
        }
    }

    /// Recovers a [`BlockOrder`] from its manifest tag.
    pub const fn from_tag(tag: u8) -> Option<Self> {
        match tag {
            0 => Some(BlockOrder::Nhd),
            1 => Some(BlockOrder::Hnd),
            _ => None,
        }
    }
}

/// Physical buffers, one variant per [`StorageFormat`].
#[derive(Debug)]
enum Buf {
    F32(Vec<f32>),
    F16(Vec<u16>),
    BF16(Vec<u16>),
    Fp8E4M3(Vec<u8>),
    /// One scale per `head_dim` codes, both in layout order.
    Int8 {
        q: Vec<i8>,
        scales: Vec<f32>,
    },
    /// Two symmetric 4-bit nibbles per byte (`lo | (hi << 4)`), one `f32` scale per `head_dim`.
    Int4 {
        packed: Vec<u8>,
        scales: Vec<f32>,
    },
    /// Hadamard-rotated packed 4-bit nibbles (`lo | (hi << 4)`), one `f32` scale per `head_dim`.
    TurboInt4 {
        packed: Vec<u8>,
        scales: Vec<f32>,
    },
}

/// KV storage in host memory, indexed by physical block.
///
/// Values are held in a [`StorageFormat`]. A value is converted **once**, when it is written;
/// after that, copy-on-write copies and moves to and from the host/disk offload tiers copy the
/// stored bytes verbatim. What a reader sees therefore never depends on how a position reached
/// its block. Writes that the format cannot represent are rejected before anything is stored
/// (see [`super::format`]).
#[derive(Debug)]
pub struct CpuKvStorage {
    data: Buf,
    layout: BlockLayout,
    head_dim: usize,
    num_kv_heads: usize,
    order: BlockOrder,
}

impl CpuKvStorage {
    /// Allocates zeroed `f32` host storage in [`BlockOrder::Nhd`].
    pub fn new(geom: &ModelGeometry, block_size: u32, num_blocks: u32) -> Self {
        Self::try_new(geom, block_size, num_blocks).expect("CPU KV storage size overflows usize")
    }

    /// Allocates zeroed `f32` storage, returning size overflow as `StorageError`.
    pub fn try_new(geom: &ModelGeometry, block_size: u32, num_blocks: u32) -> Result<Self, StorageError> {
        Self::try_with_format(geom, block_size, num_blocks, StorageFormat::F32)
    }

    /// Allocates zeroed host storage holding values in `format` with [`BlockOrder::Nhd`].
    pub fn try_with_format(
        geom: &ModelGeometry,
        block_size: u32,
        num_blocks: u32,
        format: StorageFormat,
    ) -> Result<Self, StorageError> {
        Self::try_with_options(geom, block_size, num_blocks, format, BlockOrder::default())
    }

    /// Allocates zeroed host storage in the given `format` and [`BlockOrder`].
    pub fn try_with_options(
        geom: &ModelGeometry,
        block_size: u32,
        num_blocks: u32,
        format: StorageFormat,
        order: BlockOrder,
    ) -> Result<Self, StorageError> {
        let layout = BlockLayout::new(geom, block_size, num_blocks);
        Self::with_layout_order(layout, format, geom.head_dim as usize, order)
    }

    pub(crate) fn with_layout(
        layout: BlockLayout,
        format: StorageFormat,
        head_dim: usize,
    ) -> Result<Self, StorageError> {
        Self::with_layout_order(layout, format, head_dim, BlockOrder::Nhd)
    }

    pub(crate) fn with_layout_order(
        layout: BlockLayout,
        format: StorageFormat,
        head_dim: usize,
        order: BlockOrder,
    ) -> Result<Self, StorageError> {
        let len = layout.total_elems()?;
        // Ensure standard `Vec` capacity bounds hold.
        len.checked_mul(4)
            .filter(|&bytes| bytes <= isize::MAX as usize)
            .ok_or(StorageError::SizeOverflow)?;
        let num_kv_heads = layout.width.checked_div(head_dim).unwrap_or(0);
        let data = match format {
            StorageFormat::F32 => Buf::F32(vec![0.0; len]),
            StorageFormat::F16 => Buf::F16(vec![0; len]),
            StorageFormat::BF16 => Buf::BF16(vec![0; len]),
            StorageFormat::Fp8E4M3 => Buf::Fp8E4M3(vec![0; len]),
            StorageFormat::Int8 => {
                if head_dim == 0 || !layout.width.is_multiple_of(head_dim) {
                    return Err(StorageError::Unsupported(format!(
                        "int8 storage with head_dim {head_dim} and token width {}",
                        layout.width
                    )));
                }
                Buf::Int8 {
                    q: vec![0; len],
                    scales: vec![0.0; len / head_dim],
                }
            }
            StorageFormat::Int4 => {
                if head_dim < 2 || !head_dim.is_multiple_of(2) || !layout.width.is_multiple_of(head_dim) {
                    return Err(StorageError::Unsupported(format!(
                        "int4 storage requires even head_dim >= 2 dividing token width (got head_dim={head_dim}, width={})",
                        layout.width
                    )));
                }
                Buf::Int4 {
                    packed: vec![0x77; len / 2],
                    scales: vec![0.0; len / head_dim],
                }
            }
            StorageFormat::TurboInt4 => {
                if head_dim < 2 || !head_dim.is_power_of_two() || !layout.width.is_multiple_of(head_dim) {
                    return Err(StorageError::Unsupported(format!(
                        "turbo-int4 storage requires power-of-two head_dim >= 2 dividing token width (got head_dim={head_dim}, width={})",
                        layout.width
                    )));
                }
                Buf::TurboInt4 {
                    packed: vec![0x77; len / 2],
                    scales: vec![0.0; len / head_dim],
                }
            }
        };
        Ok(CpuKvStorage {
            data,
            layout,
            head_dim,
            num_kv_heads,
            order,
        })
    }

    /// Physical ordering within each `(block, layer, K|V)` plane.
    #[inline]
    pub fn order(&self) -> BlockOrder {
        self.order
    }
    /// Head vector dimension.
    #[inline]
    pub fn head_dim(&self) -> usize {
        self.head_dim
    }
    /// Number of KV heads per token.
    #[inline]
    pub fn num_kv_heads(&self) -> usize {
        self.num_kv_heads
    }

    /// Bytes of K/V payload actually allocated (int8/int4 include scales).
    pub fn bytes(&self) -> usize {
        match &self.data {
            Buf::F32(d) => d.len() * 4,
            Buf::F16(d) | Buf::BF16(d) => d.len() * 2,
            Buf::Fp8E4M3(d) => d.len(),
            Buf::Int8 { q, scales } => q.len() + scales.len() * 4,
            Buf::Int4 { packed, scales } | Buf::TurboInt4 { packed, scales } => {
                packed.len() + scales.len() * 4
            }
        }
    }

    /// Zero-copy view of one slot's K and V. Host-only, and only for `f32` storage in `Nhd`
    /// order; other formats/orders return [`StorageError::Unsupported`].
    pub fn read(&self, block: BlockId, slot: u32, layer: u32) -> Result<(&[f32], &[f32]), StorageError> {
        if self.order != BlockOrder::Nhd {
            return Err(StorageError::Unsupported(
                "borrowed f32 Nhd read on Hnd storage; use read_head_slots_ref or read_slots_into".into(),
            ));
        }
        match self.read_slots_ref(block, slot, layer, 1)? {
            (SlotsRef::F32(k), SlotsRef::F32(v)) => Ok((k, v)),
            (k, _) => Err(StorageError::Unsupported(format!(
                "borrowed f32 reads from {} storage",
                k.format()
            ))),
        }
    }

    /// Zero-copy view of `n` consecutive slots `slot..slot + n` of one block and layer in
    /// [`BlockOrder::Nhd`], in the stored format (no decoding).
    pub fn read_slots_ref(
        &self,
        block: BlockId,
        slot: u32,
        layer: u32,
        n: usize,
    ) -> Result<(SlotsRef<'_>, SlotsRef<'_>), StorageError> {
        if self.order != BlockOrder::Nhd {
            return Err(StorageError::Unsupported(
                "read_slots_ref requires BlockOrder::Nhd; use read_head_slots_ref for Hnd".into(),
            ));
        }
        let w = self.layout.width;
        let len = n.checked_mul(w).ok_or(StorageError::SizeOverflow)?;
        let (k, v, len) = self.layout.slot_range(block, slot, layer, len, len)?;
        Ok((self.view(k, len), self.view(v, len)))
    }

    /// Zero-copy view of `n` consecutive slots `slot..slot + n` for one `(block, layer, kv_head)`
    /// in [`BlockOrder::Hnd`].
    pub fn read_head_slots_ref(
        &self,
        block: BlockId,
        slot: u32,
        layer: u32,
        kv_head: usize,
        n: usize,
    ) -> Result<(SlotsRef<'_>, SlotsRef<'_>), StorageError> {
        if self.order != BlockOrder::Hnd {
            return Err(StorageError::Unsupported(
                "read_head_slots_ref requires BlockOrder::Hnd".into(),
            ));
        }
        let b = self.layout.check_block(block)?;
        let l = layer as usize;
        if l >= self.layout.layers {
            return Err(StorageError::OutOfRange {
                what: "layer",
                value: l,
                limit: self.layout.layers,
            });
        }
        if kv_head >= self.num_kv_heads {
            return Err(StorageError::OutOfRange {
                what: "kv_head",
                value: kv_head,
                limit: self.num_kv_heads,
            });
        }
        let s = slot as usize;
        if n == 0 || s >= self.layout.block_size || n > self.layout.block_size - s {
            return Err(StorageError::OutOfRange {
                what: "slot range end",
                value: s + n,
                limit: self.layout.block_size,
            });
        }
        let be = self.layout.block_elems();
        let pe = self.layout.plane_elems();
        let hd = self.head_dim;
        let head_stride = self.layout.block_size * hd;
        let off = b * be + (l * 2) * pe + kv_head * head_stride + s * hd;
        let len = n * hd;
        Ok((self.view(off, len), self.view(off + pe, len)))
    }

    /// Elements `at..at + len` (whole head vectors).
    #[inline]
    fn view(&self, at: usize, len: usize) -> SlotsRef<'_> {
        let r = at..at + len;
        match &self.data {
            Buf::F32(d) => SlotsRef::F32(&d[r]),
            Buf::F16(d) => SlotsRef::F16(&d[r]),
            Buf::BF16(d) => SlotsRef::BF16(&d[r]),
            Buf::Fp8E4M3(d) => SlotsRef::Fp8E4M3(&d[r]),
            Buf::Int8 { q, scales } => SlotsRef::Int8 {
                q: &q[r],
                scales: &scales[at / self.head_dim..(at + len) / self.head_dim],
            },
            Buf::Int4 { packed, scales } => SlotsRef::Int4 {
                packed: &packed[at / 2..(at + len) / 2],
                scales: &scales[at / self.head_dim..(at + len) / self.head_dim],
                head_dim: self.head_dim,
            },
            Buf::TurboInt4 { packed, scales } => SlotsRef::TurboInt4 {
                packed: &packed[at / 2..(at + len) / 2],
                scales: &scales[at / self.head_dim..(at + len) / self.head_dim],
                head_dim: self.head_dim,
            },
        }
    }

    /// Encodes one contiguous slice of `f32` values into `self.data` at element range `at..at+n`.
    #[inline]
    fn write_elem_slice(&mut self, at: usize, src: &[f32]) {
        let n = src.len();
        let r = at..at + n;
        let hd = self.head_dim;
        match &mut self.data {
            Buf::F32(d) => d[r].copy_from_slice(src),
            Buf::F16(d) => format::encode_f16(src, &mut d[r]),
            Buf::BF16(d) => format::encode_bf16(src, &mut d[r]),
            Buf::Fp8E4M3(d) => format::encode_fp8_e4m3(src, &mut d[r]),
            Buf::Int8 { q, scales } => {
                format::encode_int8(src, &mut q[r], &mut scales[at / hd..(at + n) / hd], hd)
            }
            Buf::Int4 { packed, scales } => format::encode_int4(
                src,
                &mut packed[at / 2..(at + n) / 2],
                &mut scales[at / hd..(at + n) / hd],
                hd,
            ),
            Buf::TurboInt4 { packed, scales } => format::encode_turbo_int4(
                src,
                &mut packed[at / 2..(at + n) / 2],
                &mut scales[at / hd..(at + n) / hd],
                hd,
            ),
        }
    }

    /// Writes `k` and `v` without repeating `format::check_kv` (caller must have validated).
    pub(crate) fn write_slots_prechecked(
        &mut self,
        block: BlockId,
        slot: u32,
        layer: u32,
        k: &[f32],
        v: &[f32],
    ) -> Result<(), StorageError> {
        let (ko, vo, n) = self.layout.slot_range(block, slot, layer, k.len(), v.len())?;
        match self.order {
            BlockOrder::Nhd => {
                self.write_elem_slice(ko, k);
                self.write_elem_slice(vo, v);
            }
            BlockOrder::Hnd => {
                let b = block.index() as usize;
                let l = layer as usize;
                let be = self.layout.block_elems();
                let pe = self.layout.plane_elems();
                let w = self.layout.width;
                let hd = self.head_dim;
                let bs = self.layout.block_size;
                let n_slots = n / w;
                let s0 = slot as usize;
                let k_plane = b * be + (l * 2) * pe;
                let v_plane = k_plane + pe;
                for (plane_base, src) in [(k_plane, k), (v_plane, v)] {
                    for s in 0..n_slots {
                        let tok = &src[s * w..(s + 1) * w];
                        for h in 0..self.num_kv_heads {
                            let dst = plane_base + h * bs * hd + (s0 + s) * hd;
                            self.write_elem_slice(dst, &tok[h * hd..(h + 1) * hd]);
                        }
                    }
                }
            }
        }
        Ok(())
    }

    /// Exports one whole block's raw stored bytes `(payload_le_bytes, scales_le_bytes)`.
    /// Used by the persistent disk tier so stored bits never pass through float decode/encode.
    pub fn export_block_raw(&self, block: BlockId) -> Result<(Vec<u8>, Vec<u8>), StorageError> {
        let b = self.layout.check_block(block)?;
        let be = self.layout.block_elems();
        let start = b * be;
        let end = start + be;
        let hd = self.head_dim;
        let (payload, scales) = match &self.data {
            Buf::F32(d) => {
                let mut p = Vec::with_capacity(be * 4);
                for &x in &d[start..end] {
                    p.extend_from_slice(&x.to_le_bytes());
                }
                (p, Vec::new())
            }
            Buf::F16(d) | Buf::BF16(d) => {
                let mut p = Vec::with_capacity(be * 2);
                for &x in &d[start..end] {
                    p.extend_from_slice(&x.to_le_bytes());
                }
                (p, Vec::new())
            }
            Buf::Fp8E4M3(d) => (d[start..end].to_vec(), Vec::new()),
            Buf::Int8 { q, scales } => {
                let p: Vec<u8> = q[start..end].iter().map(|&x| x as u8).collect();
                let mut s = Vec::with_capacity((be / hd) * 4);
                for &x in &scales[start / hd..end / hd] {
                    s.extend_from_slice(&x.to_le_bytes());
                }
                (p, s)
            }
            Buf::Int4 { packed, scales } | Buf::TurboInt4 { packed, scales } => {
                let p = packed[start / 2..end / 2].to_vec();
                let mut s = Vec::with_capacity((be / hd) * 4);
                for &x in &scales[start / hd..end / hd] {
                    s.extend_from_slice(&x.to_le_bytes());
                }
                (p, s)
            }
        };
        Ok((payload, scales))
    }

    /// Imports one whole block's raw stored bytes produced by [`Self::export_block_raw`].
    pub fn import_block_raw(
        &mut self,
        block: BlockId,
        payload: &[u8],
        scales_bytes: &[u8],
    ) -> Result<(), StorageError> {
        let b = self.layout.check_block(block)?;
        let be = self.layout.block_elems();
        let start = b * be;
        let end = start + be;
        let hd = self.head_dim;
        let expected_payload = match &self.data {
            Buf::F32(_) => be * 4,
            Buf::F16(_) | Buf::BF16(_) => be * 2,
            Buf::Fp8E4M3(_) | Buf::Int8 { .. } => be,
            Buf::Int4 { .. } | Buf::TurboInt4 { .. } => be / 2,
        };
        let expected_scales = match &self.data {
            Buf::Int8 { .. } | Buf::Int4 { .. } | Buf::TurboInt4 { .. } => (be / hd) * 4,
            _ => 0,
        };
        if payload.len() != expected_payload {
            return Err(StorageError::ShapeMismatch {
                what: "raw block payload bytes",
                expected: expected_payload,
                got: payload.len(),
            });
        }
        if scales_bytes.len() != expected_scales {
            return Err(StorageError::ShapeMismatch {
                what: "raw block scale bytes",
                expected: expected_scales,
                got: scales_bytes.len(),
            });
        }
        match &mut self.data {
            Buf::F32(d) => {
                for (dst, &chunk) in d[start..end].iter_mut().zip(payload.as_chunks::<4>().0) {
                    *dst = f32::from_le_bytes(chunk);
                }
            }
            Buf::F16(d) | Buf::BF16(d) => {
                for (dst, &chunk) in d[start..end].iter_mut().zip(payload.as_chunks::<2>().0) {
                    *dst = u16::from_le_bytes(chunk);
                }
            }
            Buf::Fp8E4M3(d) => d[start..end].copy_from_slice(payload),
            Buf::Int8 { q, scales } => {
                for (dst, &byte) in q[start..end].iter_mut().zip(payload) {
                    *dst = byte as i8;
                }
                for (dst, &chunk) in scales[start / hd..end / hd]
                    .iter_mut()
                    .zip(scales_bytes.as_chunks::<4>().0)
                {
                    *dst = f32::from_le_bytes(chunk);
                }
            }
            Buf::Int4 { packed, scales } | Buf::TurboInt4 { packed, scales } => {
                packed[start / 2..end / 2].copy_from_slice(payload);
                for (dst, &chunk) in scales[start / hd..end / hd]
                    .iter_mut()
                    .zip(scales_bytes.as_chunks::<4>().0)
                {
                    *dst = f32::from_le_bytes(chunk);
                }
            }
        }
        Ok(())
    }

    /// Copies the stored bytes of a whole block of `src`, which must have the same format,
    /// order, and block shape.
    fn copy_block_from(
        &mut self,
        dst: BlockId,
        src: &CpuKvStorage,
        from: BlockId,
    ) -> Result<(), StorageError> {
        let (d, s) = (self.layout.check_block(dst)?, src.layout.check_block(from)?);
        let shape = |l: &BlockLayout| (l.width, l.layers, l.block_size);
        let be = self.layout.block_elems();
        let (d, s, hd) = (d * be, s * be, self.head_dim);
        if shape(&self.layout) != shape(&src.layout) || self.order != src.order {
            return Err(StorageError::Unsupported(
                "block copy between different shapes or orders".into(),
            ));
        }
        match (&mut self.data, &src.data) {
            (Buf::F32(x), Buf::F32(y)) => x[d..d + be].copy_from_slice(&y[s..s + be]),
            (Buf::F16(x), Buf::F16(y)) | (Buf::BF16(x), Buf::BF16(y)) => {
                x[d..d + be].copy_from_slice(&y[s..s + be])
            }
            (Buf::Fp8E4M3(x), Buf::Fp8E4M3(y)) => x[d..d + be].copy_from_slice(&y[s..s + be]),
            (Buf::Int8 { q, scales }, Buf::Int8 { q: q2, scales: s2 }) if hd == src.head_dim => {
                q[d..d + be].copy_from_slice(&q2[s..s + be]);
                scales[d / hd..(d + be) / hd].copy_from_slice(&s2[s / hd..(s + be) / hd]);
            }
            (
                Buf::Int4 { packed, scales },
                Buf::Int4 {
                    packed: p2,
                    scales: s2,
                },
            )
            | (
                Buf::TurboInt4 { packed, scales },
                Buf::TurboInt4 {
                    packed: p2,
                    scales: s2,
                },
            ) if hd == src.head_dim => {
                packed[d / 2..(d + be) / 2].copy_from_slice(&p2[s / 2..(s + be) / 2]);
                scales[d / hd..(d + be) / hd].copy_from_slice(&s2[s / hd..(s + be) / hd]);
            }
            _ => {
                return Err(StorageError::Unsupported(
                    "block copy between different formats".into(),
                ))
            }
        }
        Ok(())
    }
}

/// Borrowed stored values of a run of consecutive slots of one (layer, K or V) plane, in the
/// storage's own format: `n * token_width` elements (or `n * head_dim` for per-head `Hnd` reads).
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum SlotsRef<'a> {
    /// `f32` values.
    F32(&'a [f32]),
    /// IEEE binary16 bits.
    F16(&'a [u16]),
    /// bfloat16 bits.
    BF16(&'a [u16]),
    /// OCP FP8 E4M3FN bits.
    Fp8E4M3(&'a [u8]),
    /// Int8 codes; element `i` is `q[i] as f32 * scales[i / head_dim]`.
    Int8 {
        /// One code per element.
        q: &'a [i8],
        /// One scale per head vector.
        scales: &'a [f32],
    },
    /// Packed symmetric 4-bit nibbles (2 values/byte, nibble = `q + 7`, `q in -7..=7`).
    Int4 {
        /// Packed nibbles (`len == total_elems / 2`).
        packed: &'a [u8],
        /// One exact-idempotent scale per head vector.
        scales: &'a [f32],
        /// Elements per head vector.
        head_dim: usize,
    },
    /// Hadamard-rotated packed 4-bit nibbles (stored in FWHT space; `decode_into` applies inverse FWHT).
    TurboInt4 {
        /// Packed nibbles (`len == total_elems / 2`) in Hadamard space.
        packed: &'a [u8],
        /// One scale per Hadamard-rotated head vector.
        scales: &'a [f32],
        /// Elements per head vector (power of two >= 2).
        head_dim: usize,
    },
}

impl SlotsRef<'_> {
    /// Number of stored elements.
    pub fn len(&self) -> usize {
        match self {
            SlotsRef::F32(x) => x.len(),
            SlotsRef::F16(x) | SlotsRef::BF16(x) => x.len(),
            SlotsRef::Fp8E4M3(x) => x.len(),
            SlotsRef::Int8 { q, .. } => q.len(),
            SlotsRef::Int4 { packed, .. } | SlotsRef::TurboInt4 { packed, .. } => packed.len() * 2,
        }
    }

    /// Returns whether the borrowed run contains no elements.
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Format of the stored values.
    pub fn format(&self) -> StorageFormat {
        match self {
            SlotsRef::F32(_) => StorageFormat::F32,
            SlotsRef::F16(_) => StorageFormat::F16,
            SlotsRef::BF16(_) => StorageFormat::BF16,
            SlotsRef::Fp8E4M3(_) => StorageFormat::Fp8E4M3,
            SlotsRef::Int8 { .. } => StorageFormat::Int8,
            SlotsRef::Int4 { .. } => StorageFormat::Int4,
            SlotsRef::TurboInt4 { .. } => StorageFormat::TurboInt4,
        }
    }

    /// Decodes into `out`, which must have [`Self::len`] elements.
    pub fn decode_into(&self, out: &mut [f32]) {
        match self {
            SlotsRef::F32(x) => out.copy_from_slice(x),
            SlotsRef::F16(x) => format::decode_f16(x, out),
            SlotsRef::BF16(x) => format::decode_bf16(x, out),
            SlotsRef::Fp8E4M3(x) => format::decode_fp8_e4m3(x, out),
            SlotsRef::Int8 { q, scales } if !q.is_empty() => {
                format::decode_int8(q, scales, out, q.len() / scales.len())
            }
            SlotsRef::Int4 {
                packed,
                scales,
                head_dim,
            } if !packed.is_empty() => {
                format::decode_int4(packed, scales, out, *head_dim);
            }
            SlotsRef::TurboInt4 {
                packed,
                scales,
                head_dim,
            } if !packed.is_empty() => {
                format::decode_turbo_int4(packed, scales, out, *head_dim);
            }
            SlotsRef::Int8 { .. } | SlotsRef::Int4 { .. } | SlotsRef::TurboInt4 { .. } => {}
        }
    }
}

impl KvStorage for CpuKvStorage {
    fn layout(&self) -> &BlockLayout {
        &self.layout
    }

    fn residency(&self) -> Residency {
        Residency::Host
    }

    fn format(&self) -> StorageFormat {
        match &self.data {
            Buf::F32(_) => StorageFormat::F32,
            Buf::F16(_) => StorageFormat::F16,
            Buf::BF16(_) => StorageFormat::BF16,
            Buf::Fp8E4M3(_) => StorageFormat::Fp8E4M3,
            Buf::Int8 { .. } => StorageFormat::Int8,
            Buf::Int4 { .. } => StorageFormat::Int4,
            Buf::TurboInt4 { .. } => StorageFormat::TurboInt4,
        }
    }

    fn storage_bytes(&self) -> usize {
        self.bytes()
    }

    fn write_slots(
        &mut self,
        block: BlockId,
        slot: u32,
        layer: u32,
        k: &[f32],
        v: &[f32],
    ) -> Result<(), StorageError> {
        self.layout.slot_range(block, slot, layer, k.len(), v.len())?;
        // Check both planes before writing either, so a rejected write changes nothing.
        format::check_kv(self.format(), k, v)?;
        self.write_slots_prechecked(block, slot, layer, k, v)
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
        match self.order {
            BlockOrder::Nhd => {
                self.view(ko, n).decode_into(k_out);
                self.view(vo, n).decode_into(v_out);
            }
            BlockOrder::Hnd => {
                let b = block.index() as usize;
                let l = layer as usize;
                let be = self.layout.block_elems();
                let pe = self.layout.plane_elems();
                let w = self.layout.width;
                let hd = self.head_dim;
                let bs = self.layout.block_size;
                let n_slots = n / w;
                let s0 = slot as usize;
                let k_plane = b * be + (l * 2) * pe;
                let v_plane = k_plane + pe;
                for (plane_base, dst) in [(k_plane, k_out), (v_plane, v_out)] {
                    for s in 0..n_slots {
                        let tok = &mut dst[s * w..(s + 1) * w];
                        for h in 0..self.num_kv_heads {
                            let off = plane_base + h * bs * hd + (s0 + s) * hd;
                            self.view(off, hd).decode_into(&mut tok[h * hd..(h + 1) * hd]);
                        }
                    }
                }
            }
        }
        Ok(())
    }

    /// Copies the stored bytes of exactly the first `slots` slots of every (layer, K/V) plane.
    fn copy_block(&mut self, copy: BlockCopy) -> Result<(), StorageError> {
        let (s, d) = self.layout.check_copy(copy)?;
        let (be, pe, hd, bs) = (
            self.layout.block_elems(),
            self.layout.plane_elems(),
            self.head_dim,
            self.layout.block_size,
        );
        match self.order {
            BlockOrder::Nhd => {
                let n = copy.slots as usize * self.layout.width;
                for plane in 0..self.layout.layers * 2 {
                    let from = s * be + plane * pe;
                    let to = d * be + plane * pe;
                    copy_buf_within(&mut self.data, from, to, n, hd);
                }
            }
            BlockOrder::Hnd => {
                let n = copy.slots as usize * hd;
                for plane in 0..self.layout.layers * 2 {
                    for h in 0..self.num_kv_heads {
                        let head_off = plane * pe + h * bs * hd;
                        copy_buf_within(&mut self.data, s * be + head_off, d * be + head_off, n, hd);
                    }
                }
            }
        }
        Ok(())
    }

    /// Host tiers of host storage keep its format and order.
    fn new_host_tier(&self, num_blocks: u32) -> Result<CpuKvStorage, StorageError> {
        let layout = BlockLayout {
            num_blocks: num_blocks as usize,
            ..self.layout
        };
        CpuKvStorage::with_layout_order(layout, self.format(), self.head_dim, self.order)
    }

    fn export_block(
        &self,
        block: BlockId,
        tier: &mut CpuKvStorage,
        slot: BlockId,
    ) -> Result<(), StorageError> {
        tier.copy_block_from(slot, self, block)
    }

    fn import_block(
        &mut self,
        block: BlockId,
        tier: &CpuKvStorage,
        slot: BlockId,
    ) -> Result<(), StorageError> {
        self.copy_block_from(block, tier, slot)
    }

    fn block_bytes(&self) -> usize {
        self.bytes() / self.layout.num_blocks.max(1)
    }

    fn bytes_format(&self) -> &'static str {
        match (self.format(), self.order) {
            (StorageFormat::F32, BlockOrder::Nhd) => "f32 [layer][k, v][slot][head][dim] nhd",
            (StorageFormat::F32, BlockOrder::Hnd) => "f32 [layer][k, v][head][slot][dim] hnd",
            (StorageFormat::F16, BlockOrder::Nhd) => "f16 [layer][k, v][slot][head][dim] nhd",
            (StorageFormat::F16, BlockOrder::Hnd) => "f16 [layer][k, v][head][slot][dim] hnd",
            (StorageFormat::BF16, BlockOrder::Nhd) => "bf16 [layer][k, v][slot][head][dim] nhd",
            (StorageFormat::BF16, BlockOrder::Hnd) => "bf16 [layer][k, v][head][slot][dim] hnd",
            (StorageFormat::Fp8E4M3, BlockOrder::Nhd) => "fp8-e4m3 [layer][k, v][slot][head][dim] nhd",
            (StorageFormat::Fp8E4M3, BlockOrder::Hnd) => "fp8-e4m3 [layer][k, v][head][slot][dim] hnd",
            (StorageFormat::Int8, BlockOrder::Nhd) => "f32 scales + i8 [layer][k, v][slot][head][dim] nhd",
            (StorageFormat::Int8, BlockOrder::Hnd) => "f32 scales + i8 [layer][k, v][head][slot][dim] hnd",
            (StorageFormat::Int4, BlockOrder::Nhd) => "f32 scales + u4x2 [layer][k, v][slot][head][dim] nhd",
            (StorageFormat::Int4, BlockOrder::Hnd) => "f32 scales + u4x2 [layer][k, v][head][slot][dim] hnd",
            (StorageFormat::TurboInt4, BlockOrder::Nhd) => {
                "f32 scales + wht-u4x2 [layer][k, v][slot][head][dim] nhd"
            }
            (StorageFormat::TurboInt4, BlockOrder::Hnd) => {
                "f32 scales + wht-u4x2 [layer][k, v][head][slot][dim] hnd"
            }
        }
    }

    fn block_to_bytes(&self, block: BlockId, out: &mut Vec<u8>) -> Result<(), StorageError> {
        let be = self.layout.block_elems();
        let at = self.layout.check_block(block)? * be;
        out.resize(self.block_bytes(), 0);
        match self.view(at, be) {
            SlotsRef::F32(x) => put_bytes(out, x, |x| x.to_le_bytes()),
            SlotsRef::F16(x) | SlotsRef::BF16(x) => put_bytes(out, x, |x| x.to_le_bytes()),
            SlotsRef::Fp8E4M3(x) => out.copy_from_slice(x),
            SlotsRef::Int8 { q, scales } => {
                let (a, b) = out.split_at_mut(scales.len() * 4);
                put_bytes(a, scales, |x| x.to_le_bytes());
                put_bytes(b, q, |x| x.to_le_bytes());
            }
            SlotsRef::Int4 { packed, scales, .. } | SlotsRef::TurboInt4 { packed, scales, .. } => {
                let (a, b) = out.split_at_mut(scales.len() * 4);
                put_bytes(a, scales, |x| x.to_le_bytes());
                b.copy_from_slice(packed);
            }
        }
        Ok(())
    }

    fn blocks_from_bytes(
        &mut self,
        blocks: &[BlockId],
        source: &dyn BlockSource,
        threads: usize,
    ) -> Result<usize, StorageError> {
        if blocks.is_empty() {
            return Ok(0);
        }
        let (be, bytes, hd) = (self.layout.block_elems(), self.block_bytes(), self.head_dim);
        let mut place = vec![usize::MAX; self.layout.num_blocks];
        for (i, &b) in blocks.iter().enumerate() {
            let at = &mut place[self.layout.check_block(b)?];
            if *at != usize::MAX {
                return Err(StorageError::Unsupported("the same block twice".into()));
            }
            *at = i;
        }
        let map_place = |(b, part)| (place[b], part);
        let mut parts: Vec<(usize, BlockPart<'_>)> = match &mut self.data {
            Buf::F32(d) => d
                .chunks_exact_mut(be)
                .map(BlockPart::F32)
                .enumerate()
                .map(map_place)
                .collect(),
            Buf::F16(d) | Buf::BF16(d) => d
                .chunks_exact_mut(be)
                .map(BlockPart::Half)
                .enumerate()
                .map(map_place)
                .collect(),
            Buf::Fp8E4M3(d) => d
                .chunks_exact_mut(be)
                .map(BlockPart::Byte)
                .enumerate()
                .map(map_place)
                .collect(),
            Buf::Int8 { q, scales } => q
                .chunks_exact_mut(be)
                .zip(scales.chunks_exact_mut(be / hd))
                .map(|(q, s)| BlockPart::Int8(q, s))
                .enumerate()
                .map(map_place)
                .collect(),
            Buf::Int4 { packed, scales } | Buf::TurboInt4 { packed, scales } => packed
                .chunks_exact_mut(be / 2)
                .zip(scales.chunks_exact_mut(be / hd))
                .map(|(p, s)| BlockPart::Int4(p, s))
                .enumerate()
                .map(map_place)
                .collect(),
        };
        parts.retain(|(i, _)| *i != usize::MAX);
        parts.sort_unstable_by_key(|(i, _)| *i);
        let good: Vec<_> = blocks.iter().map(|_| AtomicBool::new(false)).collect();
        let todo = Mutex::new(parts.into_iter());
        let work = || loop {
            let next = todo.lock().unwrap_or_else(|e| e.into_inner()).next();
            let Some((i, mut part)) = next else { return };
            let mut at = 0usize;
            let ok = source.read_block(i, &mut |b| {
                part.put(at, b);
                at += b.len();
            });
            good[i].store(ok && at == bytes, Ordering::Relaxed);
        };
        let n_threads = threads.max(1).min(blocks.len());
        if n_threads <= 1 {
            work();
        } else {
            std::thread::scope(|s| {
                for _ in 1..n_threads {
                    s.spawn(work);
                }
                work();
            });
        }
        Ok(good.iter().take_while(|g| g.load(Ordering::Relaxed)).count())
    }

    fn write_slots_prechecked(
        &mut self,
        block: BlockId,
        slot: u32,
        layer: u32,
        k: &[f32],
        v: &[f32],
    ) -> Result<(), StorageError> {
        self.write_slots_prechecked(block, slot, layer, k, v)
    }
}

#[inline]
fn put_bytes<T: Copy, const N: usize>(dst: &mut [u8], src: &[T], to_le: impl Fn(T) -> [u8; N]) {
    for (out, &x) in dst.as_chunks_mut::<N>().0.iter_mut().zip(src) {
        *out = to_le(x);
    }
}

#[inline]
fn from_bytes<T, const N: usize>(dst: &mut [T], src: &[u8], from_le: impl Fn([u8; N]) -> T) {
    for (out, &chunk) in dst.iter_mut().zip(src.as_chunks::<N>().0) {
        *out = from_le(chunk);
    }
}

enum BlockPart<'a> {
    F32(&'a mut [f32]),
    Half(&'a mut [u16]),
    Byte(&'a mut [u8]),
    Int8(&'a mut [i8], &'a mut [f32]),
    Int4(&'a mut [u8], &'a mut [f32]),
}

impl BlockPart<'_> {
    fn put(&mut self, at: usize, b: &[u8]) {
        match self {
            BlockPart::F32(x) => from_bytes(x.get_mut(at / 4..).unwrap_or_default(), b, f32::from_le_bytes),
            BlockPart::Half(x) => from_bytes(x.get_mut(at / 2..).unwrap_or_default(), b, u16::from_le_bytes),
            BlockPart::Byte(x) => {
                if let Some(dst) = x.get_mut(at..at + b.len()) {
                    dst.copy_from_slice(b);
                }
            }
            BlockPart::Int8(q, scales) => {
                let s_bytes = scales.len() * 4;
                let (s, c) = b.split_at(b.len().min(s_bytes.saturating_sub(at)));
                from_bytes(
                    scales.get_mut(at / 4..).unwrap_or_default(),
                    s,
                    f32::from_le_bytes,
                );
                let q_at = (at + s.len()).saturating_sub(s_bytes);
                from_bytes(q.get_mut(q_at..).unwrap_or_default(), c, i8::from_le_bytes);
            }
            BlockPart::Int4(packed, scales) => {
                let s_bytes = scales.len() * 4;
                let (s, p) = b.split_at(b.len().min(s_bytes.saturating_sub(at)));
                from_bytes(
                    scales.get_mut(at / 4..).unwrap_or_default(),
                    s,
                    f32::from_le_bytes,
                );
                let p_at = (at + s.len()).saturating_sub(s_bytes);
                if let Some(dst) = packed.get_mut(p_at..p_at + p.len()) {
                    dst.copy_from_slice(p);
                }
            }
        }
    }
}

#[inline]
fn copy_buf_within(data: &mut Buf, from: usize, to: usize, n: usize, hd: usize) {
    match data {
        Buf::F32(x) => x.copy_within(from..from + n, to),
        Buf::F16(x) | Buf::BF16(x) => x.copy_within(from..from + n, to),
        Buf::Fp8E4M3(x) => x.copy_within(from..from + n, to),
        Buf::Int8 { q, scales } => {
            q.copy_within(from..from + n, to);
            scales.copy_within(from / hd..(from + n) / hd, to / hd);
        }
        Buf::Int4 { packed, scales } | Buf::TurboInt4 { packed, scales } => {
            packed.copy_within(from / 2..(from + n) / 2, to / 2);
            scales.copy_within(from / hd..(from + n) / hd, to / hd);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::pool::BlockPool;

    #[test]
    fn layout_offsets_do_not_overlap() {
        let g = ModelGeometry::preset("tiny").unwrap();
        let s = CpuKvStorage::new(&g, 4, 3);
        let pool = BlockPool::new(3, 4);
        let w = s.layout.width;
        let mut seen = std::collections::HashSet::new();
        for b in 0..3 {
            for l in 0..g.num_layers {
                for slot in 0..4 {
                    let (k, v, _) = s.layout.slot_range(pool.id_of(b), slot, l, w, w).unwrap();
                    assert!(seen.insert(k) && seen.insert(v));
                }
            }
        }
        assert_eq!(seen.len() * w, s.bytes() / 4);
    }

    #[test]
    fn copy_block_copies_only_requested_slots() {
        let g = ModelGeometry::preset("tiny").unwrap();
        for order in [BlockOrder::Nhd, BlockOrder::Hnd] {
            let mut s = CpuKvStorage::try_with_options(&g, 4, 2, StorageFormat::F32, order).unwrap();
            let pool = BlockPool::new(2, 4);
            let (a, b) = (pool.id_of(0), pool.id_of(1));
            let w = s.layout.width;
            for l in 0..g.num_layers {
                let k: Vec<f32> = (0..4 * w).map(|i| (l * 1000) as f32 + i as f32).collect();
                s.write_slots(a, 0, l, &k, &k).unwrap();
            }
            s.copy_block(BlockCopy {
                src: a,
                dst: b,
                slots: 3,
            })
            .unwrap();
            let (mut sk, mut sv, mut dk, mut dv) =
                (vec![0f32; w], vec![0f32; w], vec![0f32; w], vec![0f32; w]);
            for l in 0..g.num_layers {
                for slot in 0..4 {
                    s.read_slots_into(a, slot, l, &mut sk, &mut sv).unwrap();
                    s.read_slots_into(b, slot, l, &mut dk, &mut dv).unwrap();
                    if slot < 3 {
                        assert_eq!(sk, dk);
                        assert_eq!(sk, dv);
                    } else {
                        assert!(dk.iter().all(|&x| x == 0.0));
                    }
                }
            }
        }
    }

    #[test]
    fn raw_export_import_roundtrips_all_formats_and_orders() {
        let g = ModelGeometry::preset("tiny").unwrap();
        let pool = BlockPool::new(2, 4);
        let (b0, b1) = (pool.id_of(0), pool.id_of(1));
        let w = g.kv_elems_per_token_per_layer() as usize;
        let k: Vec<f32> = (0..4 * w).map(|i| (i as f32 - 32.0) * 0.25).collect();
        let v: Vec<f32> = k.iter().map(|x| -x).collect();
        for f in StorageFormat::ALL {
            for order in [BlockOrder::Nhd, BlockOrder::Hnd] {
                let mut s = CpuKvStorage::try_with_options(&g, 4, 2, f, order).unwrap();
                for l in 0..g.num_layers {
                    s.write_slots(b0, 0, l, &k, &v).unwrap();
                }
                let (p, sc) = s.export_block_raw(b0).unwrap();
                s.import_block_raw(b1, &p, &sc).unwrap();
                let (mut k0, mut v0, mut k1, mut v1) = (
                    vec![0f32; 4 * w],
                    vec![0f32; 4 * w],
                    vec![0f32; 4 * w],
                    vec![0f32; 4 * w],
                );
                for l in 0..g.num_layers {
                    s.read_slots_into(b0, 0, l, &mut k0, &mut v0).unwrap();
                    s.read_slots_into(b1, 0, l, &mut k1, &mut v1).unwrap();
                    assert_eq!(
                        k0.iter().map(|x| x.to_bits()).collect::<Vec<_>>(),
                        k1.iter().map(|x| x.to_bits()).collect::<Vec<_>>()
                    );
                    assert_eq!(
                        v0.iter().map(|x| x.to_bits()).collect::<Vec<_>>(),
                        v1.iter().map(|x| x.to_bits()).collect::<Vec<_>>()
                    );
                }
            }
        }
    }
}
