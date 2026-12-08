//! Host-memory reference backend.

use super::format::{self, StorageFormat};
use super::{BlockLayout, KvStorage, Residency, StorageError};
use crate::geometry::ModelGeometry;
use crate::manager::BlockCopy;
use crate::pool::BlockId;

/// Physical buffer: `f32`, or 16-bit codes of an F16/BF16 [`StorageFormat`].
#[derive(Debug)]
enum Buf {
    F32(Vec<f32>),
    Half(Vec<u16>, StorageFormat),
}

/// KV storage in one contiguous host allocation, indexed by physical block.
///
/// Values are held in a [`StorageFormat`]: `f32` (default, exact) or F16/BF16 (half the bytes;
/// writes round to nearest even and reject finite values the format cannot represent, see
/// [`super::format`]). The API always exchanges `f32`.
#[derive(Debug)]
pub struct CpuKvStorage {
    data: Buf,
    layout: BlockLayout,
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
        let len = layout.total_elems()?;
        len.checked_mul(format.bytes_per_elem())
            .ok_or(StorageError::SizeOverflow)?;
        let data = match format {
            StorageFormat::F32 => Buf::F32(vec![0.0; len]),
            f => Buf::Half(vec![0; len], f),
        };
        Ok(CpuKvStorage { data, layout })
    }

    /// Bytes of K/V payload actually allocated.
    pub fn bytes(&self) -> usize {
        match &self.data {
            Buf::F32(d) => d.len() * 4,
            Buf::Half(d, _) => d.len() * 2,
        }
    }

    /// Zero-copy view of one slot's K and V. Host-only, and only for `f32` storage: other formats
    /// return [`StorageError::Unsupported`] (use [`KvStorage::read_slots_into`]).
    pub fn read(&self, block: BlockId, slot: u32, layer: u32) -> Result<(&[f32], &[f32]), StorageError> {
        let w = self.layout.width;
        let (k, v, n) = self.layout.slot_range(block, slot, layer, w, w)?;
        match &self.data {
            Buf::F32(d) => Ok((&d[k..k + n], &d[v..v + n])),
            Buf::Half(_, f) => Err(StorageError::Unsupported(format!(
                "borrowed f32 reads from {f} storage"
            ))),
        }
    }
}

/// Borrowed stored values of a run of consecutive slots of one (layer, K or V) plane, in the
/// storage's own format: `n * token_width` elements, slot-major (`[slot][kv_head][dim]`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum SlotsRef<'a> {
    /// `f32` storage.
    F32(&'a [f32]),
    /// 16-bit codes of an F16 or BF16 [`StorageFormat`]; decode with [`format::decode`].
    Half(&'a [u16], StorageFormat),
}

impl SlotsRef<'_> {
    /// Number of stored elements.
    pub fn len(&self) -> usize {
        match self {
            SlotsRef::F32(x) => x.len(),
            SlotsRef::Half(x, _) => x.len(),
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
            SlotsRef::Half(_, f) => *f,
        }
    }
}

impl CpuKvStorage {
    /// Zero-copy view of `n` consecutive slots `slot..slot + n` of one block and layer, in the
    /// stored format (no decoding, so it works for every host format). The run must lie inside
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
        Ok(match &self.data {
            Buf::F32(d) => (SlotsRef::F32(&d[k..k + len]), SlotsRef::F32(&d[v..v + len])),
            Buf::Half(d, f) => (
                SlotsRef::Half(&d[k..k + len], *f),
                SlotsRef::Half(&d[v..v + len], *f),
            ),
        })
    }
}

fn put(data: &mut Buf, ko: usize, vo: usize, k: &[f32], v: &[f32]) -> Result<(), StorageError> {
    let n = k.len();
    match data {
        Buf::F32(d) => {
            d[ko..ko + n].copy_from_slice(k);
            d[vo..vo + n].copy_from_slice(v);
        }
        Buf::Half(d, f) => {
            // Check both planes before writing either, so a rejected write changes nothing.
            let f = *f;
            let mut kt = vec![0u16; n];
            let mut vt = vec![0u16; n];
            let unrep = |what, e: format::Unrepresentable| StorageError::Unrepresentable {
                what,
                index: e.index,
                value_bits: e.value.to_bits(),
                format: e.format,
            };
            format::encode_checked(f, k, &mut kt).map_err(|e| unrep("k", e))?;
            format::encode_checked(f, v, &mut vt).map_err(|e| unrep("v", e))?;
            d[ko..ko + n].copy_from_slice(&kt);
            d[vo..vo + n].copy_from_slice(&vt);
        }
    }
    Ok(())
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
            Buf::Half(_, f) => *f,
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
        let (ko, vo, _) = self.layout.slot_range(block, slot, layer, k.len(), v.len())?;
        put(&mut self.data, ko, vo, k, v)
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
        match &self.data {
            Buf::F32(d) => {
                k_out.copy_from_slice(&d[ko..ko + n]);
                v_out.copy_from_slice(&d[vo..vo + n]);
            }
            Buf::Half(d, f) => {
                format::decode(*f, &d[ko..ko + n], k_out);
                format::decode(*f, &d[vo..vo + n], v_out);
            }
        }
        Ok(())
    }

    fn copy_block(&mut self, copy: BlockCopy) -> Result<(), StorageError> {
        let (s, d) = self.layout.check_copy(copy)?;
        // Copy exactly the first `slots` slots of every (layer, K/V) plane, in the stored format.
        let n = copy.slots as usize * self.layout.width;
        let (be, pe) = (self.layout.block_elems(), self.layout.plane_elems());
        for plane in 0..self.layout.layers * 2 {
            let so = s * be + plane * pe;
            let dst = d * be + plane * pe;
            match &mut self.data {
                Buf::F32(x) => x.copy_within(so..so + n, dst),
                Buf::Half(x, _) => x.copy_within(so..so + n, dst),
            }
        }
        Ok(())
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
