//! Fine-grained concurrent CPU KV cache (`ConcurrentPagedKvCache`).
//!
//! Uses a `RwLock<CacheManager>` plus one `RwLock<CpuKvStorage>` (1-block storage unit) per
//! physical block, keeping 100% safe Rust (`unsafe_code = "forbid"`):
//!
//! * **Concurrent reads**: `read_into`, `read_range_into`, and `attend_fast` hold only a shared
//!   `manager.read()` lock and shared `blocks[b].read()` locks — zero writer contention across
//!   reader threads.
//! * **Parallel disjoint writes**: `write` and `write_range` hold `manager.read()` to resolve
//!   writable `(block, slot)` pairs and lock only the target sequence's own blocks exclusively.
//! * **Deadlock-free COW**: `append_tokens` executes copy-on-write under `manager.write()`,
//!   always locking `src` and `dst` in ascending block-index order.

use std::sync::RwLock;

use crate::attention::{AttendScratch, AttentionOptions, AttentionStats};
use crate::error::CacheError;
use crate::geometry::ModelGeometry;
use crate::identity::{IdentityError, ModelIdentity, NamespaceRegistry, RequestIdentity};
use crate::manager::{Admission, CacheConfig, CacheManager, PinId, SeqId};
use crate::pool::BlockId;
use crate::stats::CacheStats;
use crate::storage::{BlockOrder, CpuKvStorage, KvStorage, StorageError, StorageFormat};

/// Fine-grained multi-threaded CPU paged KV cache.
#[derive(Debug)]
pub struct ConcurrentPagedKvCache {
    manager: RwLock<CacheManager>,
    registry: RwLock<Option<NamespaceRegistry>>,
    /// One independent single-block `CpuKvStorage` behind its own `RwLock` per physical block.
    blocks: Vec<RwLock<CpuKvStorage>>,
    format: StorageFormat,
    order: BlockOrder,
    width: usize,
    layers: usize,
    block_size: usize,
}

impl ConcurrentPagedKvCache {
    /// Creates a new concurrent CPU cache with `f32` `Nhd` storage.
    pub fn new(geom: &ModelGeometry, cfg: CacheConfig) -> Result<Self, CacheError> {
        Self::with_options(geom, cfg, StorageFormat::F32, BlockOrder::Nhd)
    }

    /// Creates a new concurrent CPU cache with the specified format and block order.
    pub fn with_options(
        geom: &ModelGeometry,
        cfg: CacheConfig,
        format: StorageFormat,
        order: BlockOrder,
    ) -> Result<Self, CacheError> {
        if cfg.block_size == 0 || cfg.num_blocks == u32::MAX {
            return Err(CacheError::Storage(StorageError::Unsupported(format!(
                "{} blocks of {} slots",
                cfg.num_blocks, cfg.block_size
            ))));
        }
        let mut blocks = Vec::with_capacity(cfg.num_blocks as usize);
        for _ in 0..cfg.num_blocks {
            blocks.push(RwLock::new(CpuKvStorage::try_with_options(
                geom,
                cfg.block_size,
                1,
                format,
                order,
            )?));
        }
        Ok(ConcurrentPagedKvCache {
            manager: RwLock::new(CacheManager::new(cfg)),
            registry: RwLock::new(None),
            blocks,
            format,
            order,
            width: geom.kv_elems_per_token_per_layer() as usize,
            layers: geom.num_layers as usize,
            block_size: cfg.block_size as usize,
        })
    }

    /// Storage format used by this cache.
    pub fn format(&self) -> StorageFormat {
        self.format
    }
    /// Block ordering used by this cache.
    pub fn order(&self) -> BlockOrder {
        self.order
    }
    /// Elements per token per layer (`num_kv_heads * head_dim`).
    pub fn token_width(&self) -> usize {
        self.width
    }

    /// Binds a [`ModelIdentity`] once before the first sequence is admitted.
    pub fn set_identity(&self, model: ModelIdentity) -> Result<(), CacheError> {
        let mgr = self.manager.read().unwrap_or_else(|e| e.into_inner());
        let mut reg = self.registry.write().unwrap_or_else(|e| e.into_inner());
        if reg.is_some() || mgr.counters().sequences_created > 0 {
            return Err(CacheError::Identity(IdentityError::AlreadyInUse));
        }
        let width = model.num_kv_heads as usize * model.head_dim as usize;
        if model.num_layers as usize != self.layers || width != self.width {
            return Err(CacheError::Identity(IdentityError::GeometryMismatch(format!(
                "identity has {} layers x width {width}, storage has {} x {}",
                model.num_layers, self.layers, self.width
            ))));
        }
        let fmt = self.format.to_string();
        if model.kv_format != fmt && !model.kv_format.starts_with(&format!("{fmt}-")) {
            return Err(CacheError::Identity(IdentityError::GeometryMismatch(format!(
                "identity has {} K/V, storage holds {fmt}",
                model.kv_format
            ))));
        }
        *reg = Some(NamespaceRegistry::new(model));
        Ok(())
    }

    /// Admits a sequence in a raw namespace.
    pub fn create_sequence(&self, namespace: u64, prompt: &[u32]) -> Result<Admission, CacheError> {
        if self.registry.read().unwrap_or_else(|e| e.into_inner()).is_some()
            && namespace >= crate::identity::REGISTRY_NAMESPACE_BASE
        {
            return Err(CacheError::Identity(IdentityError::ReservedNamespace(namespace)));
        }
        self.manager
            .write()
            .unwrap_or_else(|e| e.into_inner())
            .create_sequence(namespace, prompt)
    }

    /// Admits a sequence for a [`RequestIdentity`].
    pub fn create_sequence_as(&self, req: &RequestIdentity, prompt: &[u32]) -> Result<Admission, CacheError> {
        let ns = {
            let mut reg = self.registry.write().unwrap_or_else(|e| e.into_inner());
            let r = reg
                .as_mut()
                .ok_or(CacheError::Identity(IdentityError::ModelMismatch))?;
            r.namespace(req).map_err(CacheError::Identity)?
        };
        self.manager
            .write()
            .unwrap_or_else(|e| e.into_inner())
            .create_sequence(ns, prompt)
    }

    /// Appends tokens and performs deadlock-free copy-on-write across per-block locks.
    pub fn append_tokens(&self, seq: SeqId, tokens: &[u32]) -> Result<(), CacheError> {
        let mut mgr = self.manager.write().unwrap_or_else(|e| e.into_inner());
        let copies = mgr.append_tokens(seq, tokens)?;
        for c in copies {
            let (s_idx, d_idx) = (c.src.index() as usize, c.dst.index() as usize);
            debug_assert_ne!(s_idx, d_idx);
            let (raw_payload, raw_scales) = {
                let src = self.blocks[s_idx].read().unwrap_or_else(|e| e.into_inner());
                src.export_block_raw(BlockId::physical(0))?
            };
            let mut dst = self.blocks[d_idx].write().unwrap_or_else(|e| e.into_inner());
            dst.import_block_raw(BlockId::physical(0), &raw_payload, &raw_scales)?;
        }
        Ok(())
    }

    /// Writes K/V for one position (acquires only shared manager lock + exclusive target block lock).
    pub fn write(&self, seq: SeqId, pos: usize, layer: u32, k: &[f32], v: &[f32]) -> Result<(), CacheError> {
        self.write_range(seq, pos, layer, k, v)
    }

    /// Writes K/V for consecutive positions `start..start + n` in parallel across disjoint blocks.
    pub fn write_range(
        &self,
        seq: SeqId,
        start: usize,
        layer: u32,
        k: &[f32],
        v: &[f32],
    ) -> Result<(), CacheError> {
        let w = self.width;
        if w == 0 || k.is_empty() || !k.len().is_multiple_of(w) || v.len() != k.len() {
            return Err(CacheError::Storage(StorageError::ShapeMismatch {
                what: "k/v buffers",
                expected: w,
                got: k.len(),
            }));
        }
        let n = k.len() / w;
        let end = start.checked_add(n).ok_or(CacheError::PositionOutOfRange {
            seq,
            pos: start,
            len: 0,
        })?;
        if layer as usize >= self.layers {
            return Err(CacheError::Storage(StorageError::OutOfRange {
                what: "layer",
                value: layer as usize,
                limit: self.layers,
            }));
        }
        crate::storage::format::check_kv(self.format, k, v)?;

        let mgr = self.manager.read().unwrap_or_else(|e| e.into_inner());
        mgr.writable_slot(seq, start)?;
        mgr.writable_slot(seq, end - 1)?;
        let mut pos = start;
        while pos < end {
            let (block, slot) = mgr.writable_slot(seq, pos)?;
            let run = (self.block_size - slot as usize).min(end - pos);
            let (a, b) = ((pos - start) * w, (pos - start + run) * w);
            let mut unit = self.blocks[block.index() as usize]
                .write()
                .unwrap_or_else(|e| e.into_inner());
            unit.write_slots_prechecked(BlockId::physical(0), slot, layer, &k[a..b], &v[a..b])?;
            pos += run;
        }
        Ok(())
    }

    /// Reads one position's K/V under shared manager and block read locks.
    pub fn read_into(
        &self,
        seq: SeqId,
        pos: usize,
        layer: u32,
        k_out: &mut [f32],
        v_out: &mut [f32],
    ) -> Result<(), CacheError> {
        let mgr = self.manager.read().unwrap_or_else(|e| e.into_inner());
        let (block, slot) = mgr.slot(seq, pos)?;
        let unit = self.blocks[block.index() as usize]
            .read()
            .unwrap_or_else(|e| e.into_inner());
        unit.read_slots_into(BlockId::physical(0), slot, layer, k_out, v_out)?;
        Ok(())
    }

    /// Reads consecutive positions `start..start + n` under shared manager and block read locks.
    pub fn read_range_into(
        &self,
        seq: SeqId,
        start: usize,
        layer: u32,
        k_out: &mut [f32],
        v_out: &mut [f32],
    ) -> Result<(), CacheError> {
        let w = self.width;
        if w == 0 || k_out.is_empty() || !k_out.len().is_multiple_of(w) || v_out.len() != k_out.len() {
            return Err(CacheError::Storage(StorageError::ShapeMismatch {
                what: "k/v buffers",
                expected: w,
                got: k_out.len(),
            }));
        }
        let n = k_out.len() / w;
        let end = start.checked_add(n).ok_or(CacheError::PositionOutOfRange {
            seq,
            pos: start,
            len: 0,
        })?;
        let mgr = self.manager.read().unwrap_or_else(|e| e.into_inner());
        mgr.slot(seq, end - 1)?;
        let mut pos = start;
        while pos < end {
            let (block, slot) = mgr.slot(seq, pos)?;
            let run = (self.block_size - slot as usize).min(end - pos);
            let (a, b) = ((pos - start) * w, (pos - start + run) * w);
            let unit = self.blocks[block.index() as usize]
                .read()
                .unwrap_or_else(|e| e.into_inner());
            unit.read_slots_into(
                BlockId::physical(0),
                slot,
                layer,
                &mut k_out[a..b],
                &mut v_out[a..b],
            )?;
            pos += run;
        }
        Ok(())
    }

    /// Runs zero-copy fast paged attention concurrently with other readers and disjoint writers.
    #[allow(clippy::too_many_arguments)]
    pub fn attend_fast(
        &self,
        seq: SeqId,
        layer: u32,
        start: usize,
        q: &[f32],
        out: &mut [f32],
        opts: &AttentionOptions,
        scratch: &mut AttendScratch,
    ) -> Result<AttentionStats, CacheError> {
        opts.validate(self.width)?;
        let p = &opts.params;
        let (hd, nh, nkv) = (p.head_dim, p.num_heads, p.num_kv_heads);
        let row = nh * hd;
        if q.is_empty() || !q.len().is_multiple_of(row) || out.len() != q.len() {
            return Err(CacheError::Storage(StorageError::ShapeMismatch {
                what: "q/out",
                expected: row,
                got: q.len(),
            }));
        }
        let n = q.len() / row;
        let end = start.checked_add(n).ok_or(CacheError::PositionOutOfRange {
            seq,
            pos: start,
            len: 0,
        })?;
        let mgr = self.manager.read().unwrap_or_else(|e| e.into_inner());
        mgr.slot(seq, end - 1)?;
        let table = mgr.block_table(seq)?;
        let num_blocks = end.div_ceil(self.block_size);
        let group = nh / nkv;
        let mut stats = AttentionStats::default();

        // Accumulate across blocks per-unit without duplicating the whole cache.
        let mut m = vec![f32::NEG_INFINITY; n * nh];
        let mut l = vec![0.0f32; n * nh];
        let mut pm = vec![f32::NEG_INFINITY; n * nh];
        let mut pl = vec![0.0f32; n * nh];
        let mut pout = vec![0.0f32; out.len()];
        let mut scores = vec![0.0f32; self.block_size];
        let _ = scratch;
        out.fill(0.0);

        let is_turbo = self.format == StorageFormat::TurboInt4;
        let mut q_rot_buf = Vec::new();
        let q_use: &[f32] = if is_turbo {
            q_rot_buf.extend_from_slice(q);
            for v in q_rot_buf.chunks_exact_mut(hd) {
                crate::storage::format::fwht_inplace(v);
            }
            &q_rot_buf
        } else {
            q
        };

        let min_lo = p.window.map_or(0, |w| (start + 1).saturating_sub(w));
        let sink_end = opts.sink_tokens.min(min_lo);

        for (b, &bid) in table.iter().enumerate().take(num_blocks) {
            let run_lo = b * self.block_size;
            let run_hi = ((b + 1) * self.block_size).min(end);
            if run_hi <= min_lo && run_lo >= sink_end {
                continue;
            }
            let run = run_hi - run_lo;
            let unit = self.blocks[bid.index() as usize]
                .read()
                .unwrap_or_else(|e| e.into_inner());
            let st = crate::attention::attend_fast_single_unit(
                &unit,
                layer,
                run_lo,
                run,
                start,
                n,
                q_use,
                &mut pout,
                &mut pm,
                &mut pl,
                &mut scores,
                opts,
            )?;
            stats.block_reads += st.block_reads;
            stats.positions_read += st.positions_read;
            for i in 0..n {
                for h in 0..nh {
                    let st_i = i * nh + h;
                    if pl[st_i] == 0.0 {
                        continue;
                    }
                    let new_m = m[st_i].max(pm[st_i]);
                    let sp = if m[st_i] == f32::NEG_INFINITY {
                        0.0
                    } else {
                        (m[st_i] - new_m).exp()
                    };
                    let sc = (pm[st_i] - new_m).exp();
                    l[st_i] = l[st_i] * sp + pl[st_i] * sc;
                    m[st_i] = new_m;
                    let dst = &mut out[st_i * hd..(st_i + 1) * hd];
                    let src = &pout[st_i * hd..(st_i + 1) * hd];
                    for (a, &bv) in dst.iter_mut().zip(src) {
                        *a = *a * sp + bv * sc;
                    }
                }
            }
        }
        for i in 0..n {
            for kvh in 0..nkv {
                for h in kvh * group..(kvh + 1) * group {
                    let st_i = i * nh + h;
                    if l[st_i] > 0.0 {
                        let inv = 1.0 / l[st_i];
                        out[st_i * hd..(st_i + 1) * hd].iter_mut().for_each(|a| *a *= inv);
                    }
                }
            }
        }
        if is_turbo {
            for v in out.chunks_exact_mut(hd) {
                crate::storage::format::fwht_inplace(v);
            }
        }
        Ok(stats)
    }

    /// Marks positions `0..computed` as computed.
    pub fn mark_computed(&self, seq: SeqId, computed: usize) -> Result<(), CacheError> {
        self.manager
            .write()
            .unwrap_or_else(|e| e.into_inner())
            .mark_computed(seq, computed)
    }

    /// Forks a fully computed sequence.
    pub fn fork(&self, seq: SeqId) -> Result<SeqId, CacheError> {
        self.manager.write().unwrap_or_else(|e| e.into_inner()).fork(seq)
    }

    /// Forks `seq` at any computed prefix length.
    pub fn fork_at(&self, seq: SeqId, prefix_len: usize) -> Result<SeqId, CacheError> {
        self.manager
            .write()
            .unwrap_or_else(|e| e.into_inner())
            .fork_at(seq, prefix_len)
    }

    /// Truncates `seq` to `new_len` tokens.
    pub fn truncate(&self, seq: SeqId, new_len: usize) -> Result<(), CacheError> {
        self.manager
            .write()
            .unwrap_or_else(|e| e.into_inner())
            .truncate(seq, new_len)
    }

    /// Rolls back `drop_tokens` tokens from `seq`.
    pub fn rollback(&self, seq: SeqId, drop_tokens: usize) -> Result<usize, CacheError> {
        self.manager
            .write()
            .unwrap_or_else(|e| e.into_inner())
            .rollback(seq, drop_tokens)
    }

    /// Pins a cached prefix.
    pub fn pin_prefix(&self, namespace: u64, prompt: &[u32]) -> Result<(PinId, usize), CacheError> {
        self.manager
            .write()
            .unwrap_or_else(|e| e.into_inner())
            .pin_prefix(namespace, prompt)
    }

    /// Releases a prefix pin.
    pub fn unpin_prefix(&self, pin: PinId) -> Result<(), CacheError> {
        self.manager
            .write()
            .unwrap_or_else(|e| e.into_inner())
            .unpin_prefix(pin)
    }

    /// Releases a sequence.
    pub fn release(&self, seq: SeqId) -> Result<(), CacheError> {
        self.manager
            .write()
            .unwrap_or_else(|e| e.into_inner())
            .release(seq)
    }

    /// Returns a point-in-time snapshot of cache statistics.
    pub fn stats(&self) -> CacheStats {
        self.manager.read().unwrap_or_else(|e| e.into_inner()).stats()
    }

    /// Verifies all manager and pool invariants.
    pub fn check_invariants(&self) -> Result<(), String> {
        self.manager
            .read()
            .unwrap_or_else(|e| e.into_inner())
            .check_invariants()
    }
}
