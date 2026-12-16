//! Int8 KV quantization with a full-precision residual: [`QuantizedKvStorage`].
//!
//! # Format (`int8-absmax-token-head`)
//!
//! Every (block, layer, K/V plane, slot, kv head) vector of `head_dim` values is stored as
//! `head_dim` signed bytes `q` plus one `f32` scale `s = max|x| / 127`; a value decodes as
//! `q * s` (`s = 0` and `q = 0` for an all-zero vector). The scale is per token and per head for
//! **both** K and V, so a slot can be quantized the moment it is written and nothing depends on
//! neighbouring tokens. This is simpler than KIVI (Liu et al. 2024), which quantizes keys
//! **per channel** across a token group to tame outlier channels; that per-channel key grouping
//! is *not* implemented here, and keys with strong outlier channels lose more precision than they
//! would under KIVI. Measured error on a real model is reported in the Candle integration.
//!
//! # Residual
//!
//! Up to `residual_blocks` blocks are held in a full-precision `f32` **staging** area. A block
//! is staged when it is written, and **sealed** (quantized into the int8 payload, staging freed)
//! once every layer's last slot has been written, i.e. when the block is full. Partially filled
//! blocks, which hold a sequence's newest tokens, therefore stay exact. When staging is full, the
//! least recently written staged block is sealed early (counted in
//! [`QuantStats::forced_seals`]). With `residual_blocks = 0` every write is quantized immediately.
//!
//! Non-finite inputs cannot be quantized and are rejected with
//! [`StorageError::Unrepresentable`] before anything is written.
//!
//! # Scope
//!
//! This is a **CPU reference** codec: [`KvStorage::read_slots_into`] dequantizes into `f32`, and
//! attention ([`crate::attention`]) runs on the dequantized values. There is no fused GPU kernel.
//! It demonstrates the memory saving and measures the quality cost; it is not a speed optimisation.

use super::{BlockLayout, KvStorage, Residency, StorageError, StorageFormat};
use crate::geometry::ModelGeometry;
use crate::manager::BlockCopy;
use crate::pool::BlockId;

const NIL: u32 = u32::MAX;

/// Name of the packed format, for reports.
pub const QUANT_FORMAT: &str = "int8-absmax-token-head";

/// Counters of the quantized backend.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct QuantStats {
    /// Blocks quantized because they became full.
    pub seals: u64,
    /// Blocks quantized early because the residual staging area was full.
    pub forced_seals: u64,
    /// Blocks re-staged (dequantized into staging) because a sealed block was written again.
    pub restages: u64,
    /// Blocks currently held in full precision.
    pub staged_blocks: usize,
}

/// Packed int8 KV storage with a bounded full-precision residual (see the module docs).
#[derive(Debug)]
pub struct QuantizedKvStorage {
    layout: BlockLayout,
    head_dim: usize,
    /// Packed values, same element order as the `f32` layout.
    q: Vec<i8>,
    /// One scale per `head_dim` group, in layout order (`total_elems / head_dim`).
    scales: Vec<f32>,
    /// `residual_blocks * block_elems` full-precision values.
    staging: Vec<f32>,
    /// Per physical block: its staging slot, or `NIL`.
    stage_of: Vec<u32>,
    /// Per staging slot: the block it holds, or `NIL`.
    stage_owner: Vec<u32>,
    /// Per staging slot: last write tick (for least-recently-written sealing).
    stage_tick: Vec<u64>,
    /// Per staging slot and layer: has the layer's last slot been written?
    stage_full: Vec<bool>,
    tick: u64,
    stats: QuantStats,
}

impl QuantizedKvStorage {
    /// Allocates packed int8 storage and up to `residual_blocks` full-precision staging blocks.
    pub fn new(
        geom: &ModelGeometry,
        block_size: u32,
        num_blocks: u32,
        residual_blocks: u32,
    ) -> Result<Self, StorageError> {
        let layout = BlockLayout::new(geom, block_size, num_blocks);
        let total = layout.total_elems()?;
        let head_dim = geom.head_dim as usize;
        if head_dim == 0 {
            return Err(StorageError::Unsupported("head_dim 0".into()));
        }
        let residual = (residual_blocks as usize).min(layout.num_blocks);
        let staging = residual
            .checked_mul(layout.block_elems())
            .ok_or(StorageError::SizeOverflow)?;
        Ok(QuantizedKvStorage {
            head_dim,
            q: vec![0; total],
            scales: vec![0.0; total / head_dim],
            staging: vec![0.0; staging],
            stage_of: vec![NIL; layout.num_blocks],
            stage_owner: vec![NIL; residual],
            stage_tick: vec![0; residual],
            stage_full: vec![false; residual * layout.layers],
            layout,
            tick: 0,
            stats: QuantStats::default(),
        })
    }

    /// Returns quantization counters and current staging occupancy.
    pub fn stats(&self) -> QuantStats {
        QuantStats {
            staged_blocks: self.stage_owner.iter().filter(|&&b| b != NIL).count(),
            ..self.stats
        }
    }

    /// Maximum number of blocks simultaneously held in full-precision staging.
    pub fn residual_blocks(&self) -> usize {
        self.stage_owner.len()
    }

    /// Bytes of the int8 payload plus scales (excluding the residual).
    pub fn packed_bytes(&self) -> usize {
        self.q.len() + self.scales.len() * 4
    }

    /// Bytes the same pool would take as `f32`.
    pub fn f32_equivalent_bytes(&self) -> usize {
        self.q.len() * 4
    }

    /// Is the block currently held in full precision?
    pub fn is_staged(&self, block: BlockId) -> bool {
        self.stage_of
            .get(block.index() as usize)
            .is_some_and(|&s| s != NIL)
    }

    /// The `int8-absmax-token-head` codec: quantizes `src` in vectors of `head_dim` values into
    /// `q` (same length) and one scale per vector. Public so that device implementations (the
    /// CUDA write kernel in `kvx-paged-attention`) can be checked against it bit for bit.
    /// Inputs must be finite (callers validate; see [`StorageError::Unrepresentable`]).
    pub fn quantize_into(src: &[f32], q: &mut [i8], scales: &mut [f32], head_dim: usize) {
        for ((x, qq), s) in src
            .chunks_exact(head_dim)
            .zip(q.chunks_exact_mut(head_dim))
            .zip(scales.iter_mut())
        {
            let amax = x.iter().fold(0f32, |m, v| m.max(v.abs()));
            if amax == 0.0 {
                *s = 0.0;
                qq.fill(0);
                continue;
            }
            let scale = amax / 127.0;
            let inv = 127.0 / amax;
            *s = scale;
            for (d, &v) in qq.iter_mut().zip(x) {
                *d = (v * inv).round().clamp(-127.0, 127.0) as i8;
            }
        }
    }

    /// Inverse of [`Self::quantize_into`]: `out = q * scale` per vector of `head_dim` values.
    pub fn dequantize_into(q: &[i8], scales: &[f32], out: &mut [f32], head_dim: usize) {
        for ((o, qq), &s) in out
            .chunks_exact_mut(head_dim)
            .zip(q.chunks_exact(head_dim))
            .zip(scales)
        {
            for (d, &v) in o.iter_mut().zip(qq) {
                *d = v as f32 * s;
            }
        }
    }

    fn block_base(&self, b: usize) -> usize {
        b * self.layout.block_elems()
    }

    /// Quantizes staged block `b` into the payload and frees its staging slot.
    fn seal(&mut self, b: usize, forced: bool) {
        let st = self.stage_of[b];
        debug_assert_ne!(st, NIL);
        let be = self.layout.block_elems();
        let base = self.block_base(b);
        let src = &self.staging[st as usize * be..(st as usize + 1) * be];
        let hd = self.head_dim;
        Self::quantize_into(
            src,
            &mut self.q[base..base + be],
            &mut self.scales[base / hd..(base + be) / hd],
            hd,
        );
        self.stage_of[b] = NIL;
        self.stage_owner[st as usize] = NIL;
        if forced {
            self.stats.forced_seals += 1;
        } else {
            self.stats.seals += 1;
        }
    }

    /// Ensures block `b` is staged (if there is any residual), returning its staging slot.
    fn stage(&mut self, b: usize) -> Option<usize> {
        if self.stage_owner.is_empty() {
            return None;
        }
        self.tick += 1;
        if self.stage_of[b] != NIL {
            let st = self.stage_of[b] as usize;
            self.stage_tick[st] = self.tick;
            return Some(st);
        }
        let st = match self.stage_owner.iter().position(|&o| o == NIL) {
            Some(st) => st,
            None => {
                let lru = (0..self.stage_owner.len())
                    .min_by_key(|&i| self.stage_tick[i])
                    .expect("non-empty staging");
                let owner = self.stage_owner[lru] as usize;
                self.seal(owner, true);
                lru
            }
        };
        // Start from the block's current (sealed) contents, so slots written earlier survive.
        let be = self.layout.block_elems();
        let base = self.block_base(b);
        let hd = self.head_dim;
        Self::dequantize_into(
            &self.q[base..base + be],
            &self.scales[base / hd..(base + be) / hd],
            &mut self.staging[st * be..(st + 1) * be],
            hd,
        );
        if self.scales[base / hd..(base + be) / hd].iter().any(|&s| s != 0.0) {
            self.stats.restages += 1;
        }
        self.stage_of[b] = st as u32;
        self.stage_owner[st] = b as u32;
        self.stage_tick[st] = self.tick;
        let l = self.layout.layers;
        self.stage_full[st * l..(st + 1) * l].fill(false);
        Some(st)
    }

    fn check_finite(what: &'static str, x: &[f32]) -> Result<(), StorageError> {
        match x.iter().position(|v| !v.is_finite()) {
            None => Ok(()),
            Some(i) => Err(StorageError::Unrepresentable {
                what,
                index: i,
                value_bits: x[i].to_bits(),
                format: StorageFormat::F32,
            }),
        }
    }
}

impl KvStorage for QuantizedKvStorage {
    fn layout(&self) -> &BlockLayout {
        &self.layout
    }

    fn residency(&self) -> Residency {
        Residency::Host
    }

    /// The residual's format; the sealed payload is [`QUANT_FORMAT`].
    fn format(&self) -> StorageFormat {
        StorageFormat::F32
    }

    fn storage_bytes(&self) -> usize {
        self.packed_bytes() + self.staging.len() * 4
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
        Self::check_finite("k", k)?;
        Self::check_finite("v", v)?;
        let b = block.index() as usize;
        let hd = self.head_dim;
        match self.stage(b) {
            Some(st) => {
                let be = self.layout.block_elems();
                let base = self.block_base(b);
                let off = st * be;
                self.staging[off + ko - base..off + ko - base + n].copy_from_slice(k);
                self.staging[off + vo - base..off + vo - base + n].copy_from_slice(v);
                if slot as usize + n / self.layout.width == self.layout.block_size {
                    let l = self.layout.layers;
                    self.stage_full[st * l + layer as usize] = true;
                    if self.stage_full[st * l..(st + 1) * l].iter().all(|&f| f) {
                        self.seal(b, false);
                    }
                }
            }
            None => {
                Self::quantize_into(
                    k,
                    &mut self.q[ko..ko + n],
                    &mut self.scales[ko / hd..(ko + n) / hd],
                    hd,
                );
                Self::quantize_into(
                    v,
                    &mut self.q[vo..vo + n],
                    &mut self.scales[vo / hd..(vo + n) / hd],
                    hd,
                );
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
        let b = block.index() as usize;
        let st = self.stage_of[b];
        if st != NIL {
            let off = st as usize * self.layout.block_elems();
            let base = self.block_base(b);
            k_out.copy_from_slice(&self.staging[off + ko - base..off + ko - base + n]);
            v_out.copy_from_slice(&self.staging[off + vo - base..off + vo - base + n]);
        } else {
            let hd = self.head_dim;
            Self::dequantize_into(
                &self.q[ko..ko + n],
                &self.scales[ko / hd..(ko + n) / hd],
                k_out,
                hd,
            );
            Self::dequantize_into(
                &self.q[vo..vo + n],
                &self.scales[vo / hd..(vo + n) / hd],
                v_out,
                hd,
            );
        }
        Ok(())
    }

    /// Copies the first `slots` slots through the write path, so the destination (a
    /// copy-on-write tail that is about to be appended to) is staged in full precision.
    fn copy_block(&mut self, copy: BlockCopy) -> Result<(), StorageError> {
        self.layout.check_copy(copy)?;
        if copy.slots == 0 {
            return Ok(());
        }
        let n = copy.slots as usize * self.layout.width;
        let (mut k, mut v) = (vec![0f32; n], vec![0f32; n]);
        for layer in 0..self.layout.layers as u32 {
            self.read_slots_into(copy.src, 0, layer, &mut k, &mut v)?;
            self.write_slots(copy.dst, 0, layer, &k, &v)?;
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::pool::BlockPool;

    fn geom() -> ModelGeometry {
        ModelGeometry {
            name: "q".into(),
            num_layers: 2,
            num_query_heads: 4,
            num_kv_heads: 2,
            head_dim: 8,
            dtype: crate::DType::F32,
        }
    }

    fn vals(seed: u32, n: usize) -> Vec<f32> {
        (0..n)
            .map(|i| {
                let x = (i as u32)
                    .wrapping_mul(2_654_435_761)
                    .wrapping_add(seed.wrapping_mul(40503));
                ((x >> 8) as f32 / (1u32 << 24) as f32) * 4.0 - 2.0
            })
            .collect()
    }

    #[test]
    fn codec_error_is_bounded_by_half_a_step() {
        let x = vals(1, 64);
        let mut q = vec![0i8; 64];
        let mut s = vec![0f32; 8];
        QuantizedKvStorage::quantize_into(&x, &mut q, &mut s, 8);
        let mut y = vec![0f32; 64];
        QuantizedKvStorage::dequantize_into(&q, &s, &mut y, 8);
        for g in 0..8 {
            let amax = x[g * 8..g * 8 + 8].iter().fold(0f32, |m, v| m.max(v.abs()));
            for i in g * 8..g * 8 + 8 {
                assert!((x[i] - y[i]).abs() <= amax / 254.0 * 1.0001, "{i}");
            }
            // The extreme value of each group is reproduced (up to f32 rounding).
            let im = (g * 8..g * 8 + 8)
                .max_by(|&a, &b| x[a].abs().total_cmp(&x[b].abs()))
                .unwrap();
            assert!((x[im] - y[im]).abs() <= amax * 1e-6);
        }
        // Zero groups and extremes.
        let z = [0f32; 8];
        QuantizedKvStorage::quantize_into(&z, &mut q[..8], &mut s[..1], 8);
        assert_eq!((s[0], &q[..8]), (0.0, &[0i8; 8][..]));
        let ext = [1e30, -1e30, 1.0, 0.0, -1.0, f32::MIN_POSITIVE, 3.0, -3.0];
        QuantizedKvStorage::quantize_into(&ext, &mut q[..8], &mut s[..1], 8);
        QuantizedKvStorage::dequantize_into(&q[..8], &s[..1], &mut y[..8], 8);
        assert_eq!((q[0], q[1]), (127, -127));
        assert!(
            (y[0] - 1e30).abs() <= 1e30 * 1e-6 && y[2] == 0.0,
            "1.0 is below half a step of 1e30"
        );
    }

    #[test]
    fn residual_keeps_partial_blocks_exact_and_seals_full_ones() {
        let g = geom();
        let (bs, nb) = (4u32, 4u32);
        let mut st = QuantizedKvStorage::new(&g, bs, nb, 2).unwrap();
        let pool = BlockPool::new(nb, bs);
        let w = st.layout.width;
        let b0 = pool.id_of(0);
        // Fill 3 of 4 slots in both layers: stays staged, reads back exactly.
        for l in 0..2 {
            let k = vals(l, 3 * w);
            st.write_slots(b0, 0, l, &k, &k).unwrap();
        }
        assert!(st.is_staged(b0));
        let (mut k, mut v) = (vec![0f32; 3 * w], vec![0f32; 3 * w]);
        st.read_slots_into(b0, 0, 1, &mut k, &mut v).unwrap();
        assert_eq!(k, vals(1, 3 * w));
        // Fill the last slot of layer 0 only: still staged; then layer 1: sealed.
        st.write_slots(b0, 3, 0, &vals(9, w), &vals(9, w)).unwrap();
        assert!(st.is_staged(b0));
        st.write_slots(b0, 3, 1, &vals(10, w), &vals(10, w)).unwrap();
        assert!(!st.is_staged(b0));
        assert_eq!(st.stats().seals, 1);
        st.read_slots_into(b0, 0, 1, &mut k, &mut v).unwrap();
        let want = vals(1, 3 * w);
        let err = k
            .iter()
            .zip(&want)
            .map(|(a, b)| (a - b).abs())
            .fold(0f32, f32::max);
        assert!(err > 0.0 && err < 2.0 / 127.0, "quantized, small error: {err}");
    }

    #[test]
    fn staging_overflow_forces_the_least_recent_block_to_seal() {
        let g = geom();
        let mut st = QuantizedKvStorage::new(&g, 4, 4, 2).unwrap();
        let pool = BlockPool::new(4, 4);
        let w = st.layout.width;
        for b in 0..3 {
            st.write_slots(pool.id_of(b), 0, 0, &vals(b, w), &vals(b, w))
                .unwrap();
        }
        assert!(!st.is_staged(pool.id_of(0)) && st.is_staged(pool.id_of(2)));
        assert_eq!(st.stats().forced_seals, 1);
        // The early-sealed block still reads back (quantized) and can be written again.
        let (mut k, mut v) = (vec![0f32; w], vec![0f32; w]);
        st.read_slots_into(pool.id_of(0), 0, 0, &mut k, &mut v).unwrap();
        assert!(k
            .iter()
            .zip(&vals(0, w))
            .all(|(a, b)| (a - b).abs() < 2.0 / 127.0));
        st.write_slots(pool.id_of(0), 1, 0, &vals(7, w), &vals(7, w))
            .unwrap();
        assert_eq!(st.stats().restages, 1);
        st.read_slots_into(pool.id_of(0), 1, 0, &mut k, &mut v).unwrap();
        assert_eq!(k, vals(7, w));
    }

    #[test]
    fn no_residual_quantizes_immediately_and_rejects_nonfinite() {
        let g = geom();
        let mut st = QuantizedKvStorage::new(&g, 4, 2, 0).unwrap();
        let pool = BlockPool::new(2, 4);
        let w = st.layout.width;
        let mut k = vals(3, w);
        st.write_slots(pool.id_of(1), 2, 1, &k, &k).unwrap();
        let (mut ko, mut vo) = (vec![0f32; w], vec![0f32; w]);
        st.read_slots_into(pool.id_of(1), 2, 1, &mut ko, &mut vo).unwrap();
        assert!(ko != k && ko.iter().zip(&k).all(|(a, b)| (a - b).abs() < 2.0 / 127.0));
        k[5] = f32::NAN;
        let e = st.write_slots(pool.id_of(1), 2, 1, &k, &k).unwrap_err();
        assert!(matches!(
            e,
            StorageError::Unrepresentable {
                what: "k",
                index: 5,
                ..
            }
        ));
        st.read_slots_into(pool.id_of(1), 2, 1, &mut ko, &mut vo).unwrap();
        assert!(
            ko.iter().all(|x| x.is_finite()),
            "rejected write left data intact"
        );
        assert_eq!(st.storage_bytes(), st.packed_bytes());
        // Bytes: 1 per element + 4 per head_dim group, vs 4 per element.
        assert_eq!(st.packed_bytes(), st.q.len() + st.q.len() / 8 * 4);
    }

    #[test]
    fn copy_block_stages_the_destination() {
        let g = geom();
        let mut st = QuantizedKvStorage::new(&g, 4, 3, 1).unwrap();
        let pool = BlockPool::new(3, 4);
        let w = st.layout.width;
        let (a, b) = (pool.id_of(0), pool.id_of(1));
        for l in 0..2 {
            st.write_slots(a, 0, l, &vals(l, 4 * w), &vals(l + 5, 4 * w))
                .unwrap();
        }
        assert!(!st.is_staged(a));
        st.copy_block(BlockCopy {
            src: a,
            dst: b,
            slots: 2,
        })
        .unwrap();
        assert!(st.is_staged(b));
        let (mut k1, mut v1, mut k2, mut v2) = (
            vec![0f32; 2 * w],
            vec![0f32; 2 * w],
            vec![0f32; 2 * w],
            vec![0f32; 2 * w],
        );
        for l in 0..2 {
            st.read_slots_into(a, 0, l, &mut k1, &mut v1).unwrap();
            st.read_slots_into(b, 0, l, &mut k2, &mut v2).unwrap();
            assert_eq!((&k1, &v1), (&k2, &v2));
        }
    }
}
