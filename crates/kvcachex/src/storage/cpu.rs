//! Host-memory storage: `f32`, `f16`, `bf16` or int8.

use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Mutex;

use super::format::{self, StorageFormat};
use super::{BlockLayout, BlockSource, KvStorage, Residency, StorageError};
use crate::geometry::ModelGeometry;
use crate::manager::BlockCopy;
use crate::pool::BlockId;

/// Physical buffers, one variant per [`StorageFormat`].
#[derive(Debug)]
enum Buf {
    F32(Vec<f32>),
    F16(Vec<u16>),
    BF16(Vec<u16>),
    /// One scale per `head_dim` codes, both in layout order.
    Int8 {
        q: Vec<i8>,
        scales: Vec<f32>,
    },
}

/// KV storage in host memory, indexed by physical block.
///
/// Values are held in a [`StorageFormat`]. A value is converted **once**, when it is written;
/// after that, copy-on-write copies and moves to and from the host offload tier copy the stored
/// bytes. What a reader sees therefore never depends on how a position reached its block. Writes
/// that the format cannot represent are rejected before anything is stored (see
/// [`super::format`]). The API exchanges `f32`; [`Self::read_slots_ref`] borrows the stored form.
#[derive(Debug)]
pub struct CpuKvStorage {
    data: Buf,
    layout: BlockLayout,
    head_dim: usize,
}

impl CpuKvStorage {
    /// Allocates zeroed `f32` host storage. Panics only if the size overflows `usize` or the
    /// allocation itself fails (standard `Vec` behaviour); use [`Self::try_new`] to get an error
    /// for overflow instead.
    pub fn new(geom: &ModelGeometry, block_size: u32, num_blocks: u32) -> Self {
        Self::try_new(geom, block_size, num_blocks).expect("CPU KV storage size overflows usize")
    }

    /// Allocates zeroed `f32` storage, returning size overflow as `StorageError`.
    pub fn try_new(geom: &ModelGeometry, block_size: u32, num_blocks: u32) -> Result<Self, StorageError> {
        Self::try_with_format(geom, block_size, num_blocks, StorageFormat::F32)
    }

    /// Allocates zeroed host storage holding values in `format`.
    pub fn try_with_format(
        geom: &ModelGeometry,
        block_size: u32,
        num_blocks: u32,
        format: StorageFormat,
    ) -> Result<Self, StorageError> {
        let layout = BlockLayout::new(geom, block_size, num_blocks);
        Self::with_layout(layout, format, geom.head_dim as usize)
    }

    pub(crate) fn with_layout(
        layout: BlockLayout,
        format: StorageFormat,
        head_dim: usize,
    ) -> Result<Self, StorageError> {
        let len = layout.total_elems()?;
        // The limit of a `Vec`.
        len.checked_mul(4)
            .filter(|&bytes| bytes <= isize::MAX as usize)
            .ok_or(StorageError::SizeOverflow)?;
        let data = match format {
            StorageFormat::F32 => Buf::F32(vec![0.0; len]),
            StorageFormat::F16 => Buf::F16(vec![0; len]),
            StorageFormat::BF16 => Buf::BF16(vec![0; len]),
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
        };
        Ok(CpuKvStorage {
            data,
            layout,
            head_dim,
        })
    }

    /// Bytes of K/V payload actually allocated (int8: codes and scales).
    pub fn bytes(&self) -> usize {
        match &self.data {
            Buf::F32(d) => d.len() * 4,
            Buf::F16(d) | Buf::BF16(d) => d.len() * 2,
            Buf::Int8 { q, scales } => q.len() + scales.len() * 4,
        }
    }

    /// Zero-copy view of one slot's K and V. Host-only, and only for `f32` storage: other formats
    /// return [`StorageError::Unsupported`] (use [`Self::read_slots_ref`]).
    pub fn read(&self, block: BlockId, slot: u32, layer: u32) -> Result<(&[f32], &[f32]), StorageError> {
        match self.read_slots_ref(block, slot, layer, 1)? {
            (SlotsRef::F32(k), SlotsRef::F32(v)) => Ok((k, v)),
            (k, _) => Err(StorageError::Unsupported(format!(
                "borrowed f32 reads from {} storage",
                k.format()
            ))),
        }
    }

    /// Zero-copy view of `n` consecutive slots `slot..slot + n` of one block and layer, in the
    /// stored format (no decoding, so it works for every format). The run must lie inside
    /// the block.
    pub fn read_slots_ref(
        &self,
        block: BlockId,
        slot: u32,
        layer: u32,
        n: usize,
    ) -> Result<(SlotsRef<'_>, SlotsRef<'_>), StorageError> {
        let w = self.layout.width;
        let len = n.checked_mul(w).ok_or(StorageError::SizeOverflow)?;
        let (k, v, len) = self.layout.slot_range(block, slot, layer, len, len)?;
        Ok((self.view(k, len), self.view(v, len)))
    }

    /// Elements `at..at + len` (whole head vectors).
    fn view(&self, at: usize, len: usize) -> SlotsRef<'_> {
        let r = at..at + len;
        match &self.data {
            Buf::F32(d) => SlotsRef::F32(&d[r]),
            Buf::F16(d) => SlotsRef::F16(&d[r]),
            Buf::BF16(d) => SlotsRef::BF16(&d[r]),
            Buf::Int8 { q, scales } => SlotsRef::Int8 {
                q: &q[r],
                scales: &scales[at / self.head_dim..(at + len) / self.head_dim],
            },
        }
    }

    /// Copies the stored bytes of a whole block of `src`, which must have the same format and
    /// block shape.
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
        match (&mut self.data, &src.data) {
            _ if shape(&self.layout) != shape(&src.layout) => {
                return Err(StorageError::Unsupported(
                    "block copy between different shapes".into(),
                ))
            }
            (Buf::F32(x), Buf::F32(y)) => x[d..d + be].copy_from_slice(&y[s..s + be]),
            (Buf::F16(x), Buf::F16(y)) | (Buf::BF16(x), Buf::BF16(y)) => {
                x[d..d + be].copy_from_slice(&y[s..s + be])
            }
            (Buf::Int8 { q, scales }, Buf::Int8 { q: q2, scales: s2 }) if hd == src.head_dim => {
                q[d..d + be].copy_from_slice(&q2[s..s + be]);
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

fn put_bytes<T: Copy, const N: usize>(out: &mut [u8], x: &[T], bytes: impl Fn(T) -> [u8; N]) {
    for (o, x) in out.as_chunks_mut::<N>().0.iter_mut().zip(x) {
        *o = bytes(*x);
    }
}

fn from_bytes<T, const N: usize>(out: &mut [T], b: &[u8], value: impl Fn([u8; N]) -> T) {
    for (o, b) in out.iter_mut().zip(b.as_chunks::<N>().0) {
        *o = value(*b);
    }
}

/// The values of one block, to be filled from bytes.
enum Part<'a> {
    F32(&'a mut [f32]),
    Half(&'a mut [u16]),
    Int8(&'a mut [i8], &'a mut [f32]),
}

impl Part<'_> {
    /// Stores bytes `at..at + b.len()` of the block. More bytes than the block has are ignored; pieces are cut between values.
    fn put(&mut self, at: usize, b: &[u8]) {
        match self {
            Part::F32(d) => from_bytes(d.get_mut(at / 4..).unwrap_or_default(), b, f32::from_le_bytes),
            Part::Half(d) => from_bytes(d.get_mut(at / 2..).unwrap_or_default(), b, u16::from_le_bytes),
            Part::Int8(q, scales) => {
                let codes = scales.len() * 4;
                let (s, c) = b.split_at(b.len().min(codes.saturating_sub(at)));
                from_bytes(
                    scales.get_mut(at / 4..).unwrap_or_default(),
                    s,
                    f32::from_le_bytes,
                );
                let at = (at + s.len()).saturating_sub(codes);
                from_bytes(q.get_mut(at..).unwrap_or_default(), c, i8::from_le_bytes);
            }
        }
    }
}

/// Borrowed stored values of a run of consecutive slots of one (layer, K or V) plane, in the
/// storage's own format: `n * token_width` elements, slot-major (`[slot][kv_head][dim]`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum SlotsRef<'a> {
    /// `f32` values.
    F32(&'a [f32]),
    /// IEEE binary16 bits.
    F16(&'a [u16]),
    /// bfloat16 bits.
    BF16(&'a [u16]),
    /// Int8 codes; element `i` is `q[i] as f32 * scales[i / head_dim]`.
    Int8 {
        /// One code per element.
        q: &'a [i8],
        /// One scale per head vector.
        scales: &'a [f32],
    },
}

impl SlotsRef<'_> {
    /// Number of stored elements.
    pub fn len(&self) -> usize {
        match self {
            SlotsRef::F32(x) => x.len(),
            SlotsRef::F16(x) | SlotsRef::BF16(x) => x.len(),
            SlotsRef::Int8 { q, .. } => q.len(),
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
            SlotsRef::Int8 { .. } => StorageFormat::Int8,
        }
    }

    /// Decodes into `out`, which must have [`Self::len`] elements.
    pub fn decode_into(&self, out: &mut [f32]) {
        match self {
            SlotsRef::F32(x) => out.copy_from_slice(x),
            SlotsRef::F16(x) => format::decode_f16(x, out),
            SlotsRef::BF16(x) => format::decode_bf16(x, out),
            SlotsRef::Int8 { q, scales } if !q.is_empty() => {
                format::decode_int8(q, scales, out, q.len() / scales.len())
            }
            SlotsRef::Int8 { .. } => {}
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
            Buf::Int8 { .. } => StorageFormat::Int8,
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
        let (ko, vo, n) = self.layout.slot_range(block, slot, layer, k.len(), v.len())?;
        // Check both planes before writing either, so a rejected write changes nothing.
        format::check_kv(self.format(), k, v)?;
        let hd = self.head_dim;
        for (at, x) in [(ko, k), (vo, v)] {
            let r = at..at + n;
            match &mut self.data {
                Buf::F32(d) => d[r].copy_from_slice(x),
                Buf::F16(d) => format::encode_f16(x, &mut d[r]),
                Buf::BF16(d) => format::encode_bf16(x, &mut d[r]),
                Buf::Int8 { q, scales } => {
                    format::encode_int8(x, &mut q[r], &mut scales[at / hd..(at + n) / hd], hd)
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
        self.view(ko, n).decode_into(k_out);
        self.view(vo, n).decode_into(v_out);
        Ok(())
    }

    /// Copies the stored bytes of exactly the first `slots` slots of every (layer, K/V) plane.
    fn copy_block(&mut self, copy: BlockCopy) -> Result<(), StorageError> {
        let (s, d) = self.layout.check_copy(copy)?;
        let n = copy.slots as usize * self.layout.width;
        let (be, pe, hd) = (
            self.layout.block_elems(),
            self.layout.plane_elems(),
            self.head_dim,
        );
        for plane in 0..self.layout.layers * 2 {
            let from = s * be + plane * pe;
            let to = d * be + plane * pe;
            match &mut self.data {
                Buf::F32(x) => x.copy_within(from..from + n, to),
                Buf::F16(x) | Buf::BF16(x) => x.copy_within(from..from + n, to),
                Buf::Int8 { q, scales } => {
                    q.copy_within(from..from + n, to);
                    scales.copy_within(from / hd..(from + n) / hd, to / hd);
                }
            }
        }
        Ok(())
    }

    /// Host tiers of host storage keep its format.
    fn new_host_tier(&self, num_blocks: u32) -> Result<CpuKvStorage, StorageError> {
        let layout = BlockLayout {
            num_blocks: num_blocks as usize,
            ..self.layout
        };
        CpuKvStorage::with_layout(layout, self.format(), self.head_dim)
    }

    fn export_block(
        &self,
        block: BlockId,
        tier: &mut CpuKvStorage,
        slot: BlockId,
    ) -> Result<(), StorageError> {
        tier.copy_block_from(slot, self, block)
    }

    fn block_bytes(&self) -> usize {
        self.bytes() / self.layout.num_blocks.max(1)
    }

    fn bytes_format(&self) -> &'static str {
        match self.format() {
            StorageFormat::F32 => "f32 [layer][k, v][slot][head][dim]",
            StorageFormat::F16 => "f16 [layer][k, v][slot][head][dim]",
            StorageFormat::BF16 => "bf16 [layer][k, v][slot][head][dim]",
            StorageFormat::Int8 => "f32 scales [layer][k, v][slot][head], i8 [layer][k, v][slot][head][dim]",
        }
    }

    fn block_to_bytes(&self, block: BlockId, out: &mut Vec<u8>) -> Result<(), StorageError> {
        let be = self.layout.block_elems();
        let at = self.layout.check_block(block)? * be;
        out.resize(self.block_bytes(), 0);
        match self.view(at, be) {
            SlotsRef::F32(x) => put_bytes(out, x, |x| x.to_le_bytes()),
            SlotsRef::F16(x) | SlotsRef::BF16(x) => put_bytes(out, x, |x| x.to_le_bytes()),
            SlotsRef::Int8 { q, scales } => {
                // Scales first, so that both begin at a multiple of their size.
                let (a, b) = out.split_at_mut(scales.len() * 4);
                put_bytes(a, scales, |x| x.to_le_bytes());
                put_bytes(b, q, |x| x.to_le_bytes());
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
        let (be, bytes, hd) = (self.layout.block_elems(), self.block_bytes(), self.head_dim);
        // Every thread gets the parts of the storage that it fills.
        let mut place = vec![usize::MAX; self.layout.num_blocks];
        for (i, &b) in blocks.iter().enumerate() {
            let at = &mut place[self.layout.check_block(b)?];
            if *at != usize::MAX {
                return Err(StorageError::Unsupported("the same block twice".into()));
            }
            *at = i;
        }
        let place = |(b, part)| (place[b], part);
        let mut parts: Vec<(usize, Part)> = match &mut self.data {
            Buf::F32(d) => (d.chunks_exact_mut(be).map(Part::F32).enumerate().map(place)).collect(),
            Buf::F16(d) | Buf::BF16(d) => {
                (d.chunks_exact_mut(be).map(Part::Half).enumerate().map(place)).collect()
            }
            Buf::Int8 { q, scales } => (q.chunks_exact_mut(be).zip(scales.chunks_exact_mut(be / hd)))
                .map(|(q, s)| Part::Int8(q, s))
                .enumerate()
                .map(place)
                .collect(),
        };
        parts.retain(|(i, _)| *i != usize::MAX);
        parts.sort_unstable_by_key(|(i, _)| *i);
        let good: Vec<_> = blocks.iter().map(|_| AtomicBool::new(false)).collect();
        let todo = Mutex::new(parts.into_iter());
        let work = || loop {
            let next = todo.lock().unwrap_or_else(|e| e.into_inner()).next();
            let Some((i, mut part)) = next else { return };
            let mut at = 0;
            let ok = source.read_block(i, &mut |b| {
                part.put(at, b);
                at += b.len();
            });
            good[i].store(ok && at == bytes, Ordering::Relaxed);
        };
        std::thread::scope(|s| {
            for _ in 1..threads.min(blocks.len()) {
                s.spawn(work);
            }
            work();
        });
        Ok((good.iter()).take_while(|g| g.load(Ordering::Relaxed)).count())
    }

    fn import_block(
        &mut self,
        block: BlockId,
        tier: &CpuKvStorage,
        slot: BlockId,
    ) -> Result<(), StorageError> {
        self.copy_block_from(block, tier, slot)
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
        let mut s = CpuKvStorage::new(&g, 4, 2);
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
        for l in 0..g.num_layers {
            for slot in 0..4 {
                let (src, _) = s.read(a, slot, l).unwrap();
                let (dst, dv) = s.read(b, slot, l).unwrap();
                if slot < 3 {
                    assert_eq!(src, dst);
                    assert_eq!(src, dv);
                } else {
                    assert!(dst.iter().all(|&x| x == 0.0));
                }
            }
        }
        assert!(s
            .copy_block(BlockCopy {
                src: a,
                dst: a,
                slots: 1
            })
            .is_err());
        assert!(s
            .copy_block(BlockCopy {
                src: a,
                dst: b,
                slots: 5
            })
            .is_err());
    }
}
