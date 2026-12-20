//! Batched paged decode: one launch per layer serves the new query row of every sequence in a
//! batch (`kernel_batch.cu`), reading K/V through a flattened page table that is uploaded **once
//! per scheduler step** ([`BatchDecoder::set_plan`]) and reused by every layer's write and
//! attention ([`BatchDecoder::write`], [`BatchDecoder::decode`]).
//!
//! This replaces, for decode batches, the per-sequence loop over [`crate::PagedAttention`], whose
//! single cached block table is re-uploaded every time consecutive calls belong to different
//! sequences (2 x layers x sequences uploads per step for f16/int8 pools: write + attend). The
//! single-sequence kernels stay the oracle and the fallback; this module is opt-in for callers.
//!
//! # Safety boundary
//!
//! [`BatchDecoder::set_plan`] validates the plan (page ids inside the pool, every page list long
//! enough for the positions it is read or written at, lengths >= 1, offsets fit u32) and keeps a
//! host summary (layout, sequence count, longest length). Every launch re-checks its buffers
//! against that summary (pool and scale lengths for the layout, q/out/k/v lengths for the
//! sequence count, layer < layers, head_dim compiled, head grouping). Together these bound every
//! address the kernels form; each `unsafe` launch states the argument correspondence.
//!
//! # Stale plans
//!
//! Each upload bumps a generation counter ([`BatchDecoder::plan_generation`]). A caller that
//! changes page membership (copy-on-write, append into a new block, eviction) must call
//! `set_plan` again before the next launch; launching against a plan whose layout differs from
//! the pool's is rejected. Callers should take copy-on-write for every sequence BEFORE building
//! the plan (KVCacheX `device_write_target`), so that the plan stays valid for all layers.

use std::sync::Arc;

use cudarc::driver::{
    CudaFunction, CudaSlice, CudaStream, CudaView, CudaViewMut, LaunchConfig, PushKernelArg,
};

use crate::{invalid, plan_split_k, ptx_for_device, Error, KvPool, KvPoolMut, PoolLayout, SplitPlan};

/// CUDA source of the batched decode kernels.
pub const BATCH_SRC: &str = include_str!("kernel_batch.cu");
/// Head dims the batched decode is compiled for (`32 * DPL`, DPL = 2, 4, 8).
pub const BATCH_HEAD_DIMS: [usize; 3] = [64, 128, 256];
/// Must equal `KVX_B_THREADS` / `KVX_B_MAX_HPB` / `KVX_B_NO_WRITE` in `kernel_batch.cu`.
const THREADS: u32 = 128;
pub const BATCH_MAX_HEADS_PER_BLOCK: usize = 4;
const NO_WRITE: u32 = u32::MAX;

/// One sequence of a decode batch.
#[derive(Debug, Clone, Copy)]
pub struct BatchSeq<'a> {
    /// Block ids in position order (`kvcachex` `BlockId::index`). Must cover `0 .. len`.
    pub pages: &'a [u32],
    /// Positions attended, the new row included (`index_pos + 1`).
    pub len: usize,
    /// Position the new K/V row is written to by [`BatchDecoder::write`] (normally `len - 1`),
    /// or `None` when that position is already stored (prefix hit).
    pub write_pos: Option<usize>,
}

/// Launch and upload counters (for benchmarks; cheap to read).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct BatchCounters {
    pub plan_uploads: u64,
    pub plan_bytes: u64,
    pub decode_launches: u64,
    pub combine_launches: u64,
    pub write_launches: u64,
}

#[derive(Debug, Clone, Copy)]
struct PlanInfo {
    layout: PoolLayout,
    n_seqs: usize,
    max_len: usize,
    words: usize,
}

/// Compiled batched kernels, a device-resident plan and a reusable split-K workspace, on one
/// stream (the caller's: launches are ordered with its other work).
pub struct BatchDecoder {
    stream: Arc<CudaStream>,
    sms: usize,
    /// `[format][dim]`: format f32 / f16 / int8, dim 64 / 128 / 256.
    decode: [[CudaFunction; 3]; 3],
    combine: CudaFunction,
    write: [CudaFunction; 3],
    plan_dev: Option<CudaSlice<u32>>,
    plan: Option<PlanInfo>,
    host: Vec<u32>,
    generation: u64,
    part_ml: Option<CudaSlice<f32>>,
    part_acc: Option<CudaSlice<f32>>,
    chunk_override: Option<usize>,
    last_split: Option<SplitPlan>,
    counters: BatchCounters,
    seq_fastest: bool,
}

impl std::fmt::Debug for BatchDecoder {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("BatchDecoder")
            .field("plan", &self.plan)
            .field("generation", &self.generation)
            .field("counters", &self.counters)
            .finish_non_exhaustive()
    }
}

fn fmt_index(pool: &KvPool<'_>) -> usize {
    match pool {
        KvPool::F32(_) => 0,
        KvPool::F16(_) => 1,
        KvPool::Int8 { .. } => 2,
    }
}

fn as_u32(x: usize, what: &str) -> Result<u32, Error> {
    u32::try_from(x).map_err(|_| invalid(format!("{what} {x} exceeds u32")))
}

/// Builds the plan words `[indptr | lens | wpos | pages]` after validating every sequence against
/// `layout`. Pure (no GPU), so it is unit-tested on any machine.
pub fn build_plan(layout: &PoolLayout, seqs: &[BatchSeq<'_>]) -> Result<Vec<u32>, Error> {
    layout.sizes()?;
    let b = seqs.len();
    if b == 0 {
        return Err(invalid("a decode batch needs at least one sequence"));
    }
    let mut words = Vec::with_capacity(3 * b + 1 + seqs.iter().map(|s| s.pages.len()).sum::<usize>());
    words.push(0u32);
    let mut off = 0usize;
    for (i, s) in seqs.iter().enumerate() {
        if s.len == 0 || s.len > crate::SPLITK_MAX_POSITIONS {
            return Err(invalid(format!(
                "sequence {i}: length {} outside 1 ..= 2^31",
                s.len
            )));
        }
        let need = s.len.div_ceil(layout.block_size);
        if s.pages.len() < need {
            return Err(invalid(format!(
                "sequence {i}: {} pages, {} positions need {need}",
                s.pages.len(),
                s.len
            )));
        }
        if let Some(w) = s.write_pos {
            // The kernels write position w through pages[w / block_size]; keep it inside the
            // attended range so the row is also read back this step.
            if w >= s.len {
                return Err(invalid(format!(
                    "sequence {i}: write position {w} >= length {}",
                    s.len
                )));
            }
        }
        if let Some(bad) = s.pages.iter().find(|&&p| p as usize >= layout.num_blocks) {
            return Err(invalid(format!(
                "sequence {i}: block id {bad} >= pool size {}",
                layout.num_blocks
            )));
        }
        off = off
            .checked_add(s.pages.len())
            .filter(|&o| o <= u32::MAX as usize - (3 * b + 1))
            .ok_or_else(|| invalid("plan has too many pages"))?;
        words.push(off as u32);
    }
    for s in seqs {
        words.push(as_u32(s.len, "length")?);
    }
    for s in seqs {
        words.push(match s.write_pos {
            Some(w) => as_u32(w, "write position")?,
            None => NO_WRITE,
        });
    }
    for s in seqs {
        words.extend_from_slice(s.pages);
    }
    Ok(words)
}

impl BatchDecoder {
    /// Compiles (once per process and architecture) and loads the batched kernels for the device
    /// of `stream`.
    pub fn new(stream: Arc<CudaStream>) -> Result<Self, Error> {
        let ctx = stream.context().clone();
        let (major, minor) = ctx.compute_capability()?;
        let (ptx, _arch) = ptx_for_device(BATCH_SRC, major, minor)?;
        let m = ctx.load_module(ptx)?;
        let f = |n: &str| m.load_function(n);
        let decode = [
            [
                f("kvx_batch_decode_f32_d64")?,
                f("kvx_batch_decode_f32_d128")?,
                f("kvx_batch_decode_f32_d256")?,
            ],
            [
                f("kvx_batch_decode_f16_d64")?,
                f("kvx_batch_decode_f16_d128")?,
                f("kvx_batch_decode_f16_d256")?,
            ],
            [
                f("kvx_batch_decode_i8_d64")?,
                f("kvx_batch_decode_i8_d128")?,
                f("kvx_batch_decode_i8_d256")?,
            ],
        ];
        let write = [
            f("kvx_batch_write_f32")?,
            f("kvx_batch_write_f16")?,
            f("kvx_batch_write_i8")?,
        ];
        let combine = f("kvx_batch_combine_f32")?;
        let sms = ctx
            .attribute(cudarc::driver::sys::CUdevice_attribute::CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT)?
            .max(1) as usize;
        Ok(Self {
            stream,
            sms,
            decode,
            combine,
            write,
            plan_dev: None,
            plan: None,
            host: Vec::new(),
            generation: 0,
            part_ml: None,
            part_acc: None,
            chunk_override: None,
            last_split: None,
            counters: BatchCounters::default(),
            seq_fastest: false,
        })
    }

    pub fn stream(&self) -> &Arc<CudaStream> {
        &self.stream
    }

    pub fn counters(&self) -> BatchCounters {
        self.counters
    }

    /// Generation of the current plan (bumped by every [`Self::set_plan`]; 0 = none yet).
    pub fn plan_generation(&self) -> u64 {
        self.generation
    }

    /// Sequences in the current plan.
    pub fn plan_len(&self) -> usize {
        self.plan.map_or(0, |p| p.n_seqs)
    }

    /// Fixes the positions per split (benchmark sweeps); `None` = automatic.
    pub fn set_split_chunk(&mut self, chunk: Option<usize>) {
        self.chunk_override = chunk.filter(|&c| c > 0);
    }

    /// Thread-block order of the decode launch: `false` (default) = sequence-major, `true` =
    /// sequence-fastest (blocks of different sequences over the same pages run next to each other;
    /// an L2-reuse experiment for shared prefixes). Results are identical; only timing differs.
    pub fn set_seq_fastest(&mut self, on: bool) {
        self.seq_fastest = on;
    }

    pub fn last_split(&self) -> Option<SplitPlan> {
        self.last_split
    }

    /// Validates and uploads the plan for one scheduler step (one host-to-device copy). Returns
    /// the new generation. Reuse it for every layer of the step.
    pub fn set_plan(&mut self, layout: &PoolLayout, seqs: &[BatchSeq<'_>]) -> Result<u64, Error> {
        let words = build_plan(layout, seqs)?;
        // Forget the old plan first: if the upload fails, no launch may use a half-written plan.
        self.plan = None;
        if self.plan_dev.as_ref().is_none_or(|d| d.len() < words.len()) {
            self.plan_dev = Some(
                self.stream
                    .alloc_zeros::<u32>(words.len().next_power_of_two().max(256))?,
            );
        }
        let dev = self
            .plan_dev
            .as_mut()
            .ok_or_else(|| invalid("plan buffer missing"))?;
        let mut dst = dev.slice_mut(..words.len());
        self.stream.memcpy_htod(&words, &mut dst)?;
        self.counters.plan_uploads += 1;
        self.counters.plan_bytes += (words.len() * 4) as u64;
        self.plan = Some(PlanInfo {
            layout: *layout,
            n_seqs: seqs.len(),
            max_len: seqs.iter().map(|s| s.len).max().unwrap_or(1),
            words: words.len(),
        });
        self.host = words;
        self.generation += 1;
        Ok(self.generation)
    }

    fn plan_for(&self, layout: &PoolLayout) -> Result<PlanInfo, Error> {
        let p = self.plan.ok_or_else(|| invalid("no batch plan uploaded"))?;
        if p.layout != *layout {
            return Err(invalid(format!(
                "plan was built for {:?}, launch uses {layout:?}",
                p.layout
            )));
        }
        Ok(p)
    }

    fn check_pool(pool: &KvPool<'_>, layout: &PoolLayout) -> Result<(usize, usize), Error> {
        let (plane, block_elems, total) = layout.sizes()?;
        if pool.elems() != total {
            return Err(invalid(format!(
                "{} pool has {} elements, layout needs {total}",
                pool.format_name(),
                pool.elems()
            )));
        }
        if let KvPool::Int8 { scales, .. } = pool {
            if scales.len() != total / layout.head_dim {
                return Err(invalid(format!(
                    "int8 pool has {} scales, layout needs {}",
                    scales.len(),
                    total / layout.head_dim
                )));
            }
        }
        Ok((plane, block_elems))
    }

    /// Attention of `q` (`[n_seqs, n_heads, head_dim]` f32, one row per plan sequence) into `out`
    /// (same shape), reading layer `layer` of `pool` through the current plan.
    #[allow(clippy::too_many_arguments)]
    pub fn decode(
        &mut self,
        pool: KvPool<'_>,
        layout: &PoolLayout,
        layer: usize,
        n_heads: usize,
        scale: f32,
        q: &CudaView<'_, f32>,
        out: &mut CudaViewMut<'_, f32>,
    ) -> Result<(), Error> {
        let p = self.plan_for(layout)?;
        let (plane, block_elems) = Self::check_pool(&pool, layout)?;
        let dim = BATCH_HEAD_DIMS
            .iter()
            .position(|&d| d == layout.head_dim)
            .ok_or_else(|| {
                invalid(format!(
                    "batched decode is compiled for head_dim {BATCH_HEAD_DIMS:?}, not {}",
                    layout.head_dim
                ))
            })?;
        if layer >= layout.layers {
            return Err(invalid(format!("layer {layer} >= {}", layout.layers)));
        }
        if n_heads == 0 || !n_heads.is_multiple_of(layout.kv_heads) {
            return Err(invalid(format!(
                "n_heads {n_heads} must be a non-zero multiple of kv_heads {}",
                layout.kv_heads
            )));
        }
        if !scale.is_finite() {
            return Err(invalid(format!("scale {scale} is not finite")));
        }
        let rows = p
            .n_seqs
            .checked_mul(n_heads)
            .ok_or_else(|| invalid("rows overflow"))?;
        let elems = rows
            .checked_mul(layout.head_dim)
            .ok_or_else(|| invalid("q overflows"))?;
        if q.len() != elems || out.len() != elems {
            return Err(invalid(format!(
                "q has {} and out {} elements, {} sequences x {n_heads} heads x {} need {elems}",
                q.len(),
                out.len(),
                p.n_seqs,
                layout.head_dim
            )));
        }
        let split = plan_split_k(
            p.n_seqs,
            n_heads,
            layout.kv_heads,
            p.max_len,
            self.sms,
            self.chunk_override,
        );
        debug_assert!(split.hpb <= BATCH_MAX_HEADS_PER_BLOCK);
        let groups = p.n_seqs * (n_heads / split.hpb);
        if groups > i32::MAX as usize || split.splits > 65_535 || rows > i32::MAX as usize {
            return Err(invalid(format!("batched grid too large: {split:?}, {rows} rows")));
        }
        let ml_len = rows
            .checked_mul(split.splits)
            .and_then(|x| x.checked_mul(2))
            .ok_or_else(|| invalid("partials overflow"))?;
        let acc_len = rows
            .checked_mul(split.splits)
            .and_then(|x| x.checked_mul(layout.head_dim))
            .ok_or_else(|| invalid("partials overflow"))?;
        if self.part_ml.as_ref().is_none_or(|b| b.len() < ml_len) {
            self.part_ml = Some(self.stream.alloc_zeros::<f32>(ml_len.max(2))?);
        }
        if self.part_acc.as_ref().is_none_or(|b| b.len() < acc_len) {
            self.part_acc = Some(self.stream.alloc_zeros::<f32>(acc_len.max(1))?);
        }
        let plan_dev = self
            .plan_dev
            .as_ref()
            .ok_or_else(|| invalid("plan buffer missing"))?;
        let plan_view = plan_dev.slice(..p.words);
        let part_ml = self
            .part_ml
            .as_mut()
            .ok_or_else(|| invalid("workspace missing"))?;
        let part_acc = self
            .part_acc
            .as_mut()
            .ok_or_else(|| invalid("workspace missing"))?;
        let (n_seqs32, n_heads32, kvh32) = (
            as_u32(p.n_seqs, "n_seqs")?,
            as_u32(n_heads, "n_heads")?,
            as_u32(layout.kv_heads, "kv_heads")?,
        );
        let (bs32, layer32) = (as_u32(layout.block_size, "block_size")?, as_u32(layer, "layer")?);
        let (hpb32, chunk32, splits32) = (
            as_u32(split.hpb, "hpb")?,
            as_u32(split.chunk, "chunk")?,
            as_u32(split.splits, "splits")?,
        );
        let (block_elems64, plane64) = (block_elems as u64, plane as u64);
        let seq_fastest32 = u32::from(self.seq_fastest);
        let func = &self.decode[fmt_index(&pool)][dim];
        let cfg = LaunchConfig {
            grid_dim: (groups as u32, splits32, 1),
            block_dim: (THREADS, 1, 1),
            shared_mem_bytes: 0,
        };
        let mut launch = self.stream.launch_builder(func);
        launch.arg(q);
        match &pool {
            // f32/f16: the scale pointer is never read; pass the payload as a placeholder.
            KvPool::F32(b) => launch.arg(*b).arg(*b),
            KvPool::F16(b) => launch.arg(*b).arg(*b),
            KvPool::Int8 { q: payload, scales } => launch.arg(*payload).arg(*scales),
        };
        launch
            .arg(&plan_view)
            .arg(&mut *out)
            .arg(&mut *part_acc)
            .arg(&mut *part_ml)
            .arg(&n_seqs32)
            .arg(&n_heads32)
            .arg(&kvh32)
            .arg(&bs32)
            .arg(&block_elems64)
            .arg(&plane64)
            .arg(&layer32)
            .arg(&hpb32)
            .arg(&chunk32)
            .arg(&splits32)
            .arg(&scale)
            .arg(&seq_fastest32);
        // SAFETY: arguments match `kvx_batch_decode_{f32,f16,i8}_d{64,128,256}` (KVX_B_ENTRY) in
        // order and type. The plan (validated by build_plan for this layout) gives each sequence b
        // a page list covering positions < lens[b], every id < num_blocks; the kernel reads pages
        // only for t < lens[b], so every K/V element (block, layer < layers, plane, slot, kv head
        // < kv_heads, d < head_dim = the compiled dim) lies inside the pool, whose length (and the
        // int8 scale count) equals the layout's. q/out hold n_seqs * n_heads * head_dim floats and
        // the grid covers exactly n_seqs * (n_heads / hpb) blocks with hpb | n_heads / kv_heads
        // (plan_split_k) and hpb <= KVX_B_MAX_HPB. The workspace holds rows * splits * head_dim
        // and rows * splits * 2 floats. The plan view holds exactly the words read.
        #[allow(unsafe_code)]
        let _ev = unsafe { launch.launch(cfg) }?;
        self.counters.decode_launches += 1;
        if split.splits > 1 {
            let (part_ml, part_acc) = (&*part_ml, &*part_acc);
            let hd32 = as_u32(layout.head_dim, "head_dim")?;
            let cfg = LaunchConfig {
                grid_dim: (rows as u32, 1, 1),
                block_dim: (THREADS, 1, 1),
                shared_mem_bytes: 0,
            };
            let mut launch = self.stream.launch_builder(&self.combine);
            launch
                .arg(part_acc)
                .arg(part_ml)
                .arg(&mut *out)
                .arg(&hd32)
                .arg(&splits32);
            // SAFETY: matches `kvx_batch_combine_f32`; one block per row < rows, reading
            // rows * splits partials (sized above, written by the launch just queued on the same
            // stream) and writing head_dim floats of row `row` of out (rows * head_dim floats).
            #[allow(unsafe_code)]
            let _ev = unsafe { launch.launch(cfg) }?;
            self.counters.combine_launches += 1;
        }
        self.last_split = Some(split);
        Ok(())
    }

    /// Writes each plan sequence's new K/V row (`k`, `v`: `[n_seqs, kv_heads * head_dim]` f32)
    /// into layer `layer` at its `write_pos` (sequences without one are skipped). f32 pools copy,
    /// f16 pools round to nearest even, int8 pools quantize per (position, kv head) vector exactly
    /// as KVCacheX's host codec does.
    pub fn write(
        &mut self,
        pool: KvPoolMut<'_>,
        layout: &PoolLayout,
        layer: usize,
        k: &CudaView<'_, f32>,
        v: &CudaView<'_, f32>,
    ) -> Result<(), Error> {
        let p = self.plan_for(layout)?;
        let (plane, block_elems, total) = layout.sizes()?;
        let width = layout.kv_heads * layout.head_dim;
        let elems = p
            .n_seqs
            .checked_mul(width)
            .ok_or_else(|| invalid("rows overflow"))?;
        if k.len() != elems || v.len() != elems {
            return Err(invalid(format!(
                "k/v have {}/{} elements, need {elems}",
                k.len(),
                v.len()
            )));
        }
        if layer >= layout.layers {
            return Err(invalid(format!("layer {layer} >= {}", layout.layers)));
        }
        let (n_seqs32, width32, bs32, layer32) = (
            as_u32(p.n_seqs, "n_seqs")?,
            as_u32(width, "width")?,
            as_u32(layout.block_size, "block_size")?,
            as_u32(layer, "layer")?,
        );
        let (block_elems64, plane64) = (block_elems as u64, plane as u64);
        let plan_dev = self
            .plan_dev
            .as_ref()
            .ok_or_else(|| invalid("plan buffer missing"))?;
        let plan_view = plan_dev.slice(..p.words);
        let blocks = |work: usize| (work.div_ceil(256)).clamp(1, 4096) as u32;
        match pool {
            KvPoolMut::F32(buf) => {
                if buf.len() != total {
                    return Err(invalid(format!(
                        "f32 pool has {} elements, layout needs {total}",
                        buf.len()
                    )));
                }
                let cfg = LaunchConfig {
                    grid_dim: (blocks(elems), 1, 1),
                    block_dim: (256, 1, 1),
                    shared_mem_bytes: 0,
                };
                let mut launch = self.stream.launch_builder(&self.write[0]);
                launch
                    .arg(k)
                    .arg(v)
                    .arg(buf)
                    .arg(&plan_view)
                    .arg(&n_seqs32)
                    .arg(&width32)
                    .arg(&bs32)
                    .arg(&block_elems64)
                    .arg(&plane64)
                    .arg(&layer32);
                // SAFETY: matches `kvx_batch_write_f32`. idx < n_seqs * width reads k/v in bounds
                // (lengths checked); row b writes position wpos[b] < lens[b] (build_plan) through
                // its page list (covers lens[b], ids < num_blocks), layer < layers, element <
                // width: inside the pool (length = layout total, checked). Grid-stride loop.
                #[allow(unsafe_code)]
                let _ev = unsafe { launch.launch(cfg) }?;
            }
            KvPoolMut::F16(buf) => {
                if buf.len() != total {
                    return Err(invalid(format!(
                        "f16 pool has {} elements, layout needs {total}",
                        buf.len()
                    )));
                }
                let cfg = LaunchConfig {
                    grid_dim: (blocks(elems), 1, 1),
                    block_dim: (256, 1, 1),
                    shared_mem_bytes: 0,
                };
                let mut launch = self.stream.launch_builder(&self.write[1]);
                launch
                    .arg(k)
                    .arg(v)
                    .arg(buf)
                    .arg(&plan_view)
                    .arg(&n_seqs32)
                    .arg(&width32)
                    .arg(&bs32)
                    .arg(&block_elems64)
                    .arg(&plane64)
                    .arg(&layer32);
                // SAFETY: as for the f32 write above, with u16 elements (`kvx_batch_write_f16`).
                #[allow(unsafe_code)]
                let _ev = unsafe { launch.launch(cfg) }?;
            }
            KvPoolMut::Int8 { q, scales } => {
                if q.len() != total || scales.len() != total / layout.head_dim {
                    return Err(invalid(format!(
                        "int8 pool has {} elements / {} scales, layout needs {total} / {}",
                        q.len(),
                        scales.len(),
                        total / layout.head_dim
                    )));
                }
                let hd32 = as_u32(layout.head_dim, "head_dim")?;
                let warps = p.n_seqs * layout.kv_heads * 2;
                let cfg = LaunchConfig {
                    grid_dim: (
                        (warps * 32).div_ceil(THREADS as usize).clamp(1, 4096) as u32,
                        1,
                        1,
                    ),
                    block_dim: (THREADS, 1, 1),
                    shared_mem_bytes: 0,
                };
                let mut launch = self.stream.launch_builder(&self.write[2]);
                launch
                    .arg(k)
                    .arg(v)
                    .arg(q)
                    .arg(scales)
                    .arg(&hd32)
                    .arg(&plan_view)
                    .arg(&n_seqs32)
                    .arg(&width32)
                    .arg(&bs32)
                    .arg(&block_elems64)
                    .arg(&plane64)
                    .arg(&layer32);
                // SAFETY: matches `kvx_batch_write_i8`. One warp per (row, kv head, plane) < warps
                // (grid-stride over whole warps: block size is a multiple of 32, so the shuffles
                // see full warps); reads head_dim floats of row b in bounds and writes head_dim
                // codes + one scale at a vector inside the pool (as for f32 above; scale index =
                // element index / head_dim < scale count, checked).
                #[allow(unsafe_code)]
                let _ev = unsafe { launch.launch(cfg) }?;
            }
        }
        self.counters.write_launches += 1;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn layout() -> PoolLayout {
        PoolLayout {
            num_blocks: 10,
            layers: 2,
            block_size: 16,
            kv_heads: 2,
            head_dim: 64,
        }
    }

    #[test]
    fn plan_words_layout() {
        let a = [3u32, 1];
        let b = [3u32, 4, 5];
        let w = build_plan(
            &layout(),
            &[
                BatchSeq {
                    pages: &a,
                    len: 17,
                    write_pos: Some(16),
                },
                BatchSeq {
                    pages: &b,
                    len: 33,
                    write_pos: None,
                },
            ],
        )
        .unwrap();
        assert_eq!(w, vec![0, 2, 5, 17, 33, 16, u32::MAX, 3, 1, 3, 4, 5]);
    }

    #[test]
    fn plan_rejects_short_page_list_and_bad_ids() {
        let l = layout();
        assert!(build_plan(
            &l,
            &[BatchSeq {
                pages: &[1],
                len: 17,
                write_pos: None
            }]
        )
        .is_err());
        assert!(build_plan(
            &l,
            &[BatchSeq {
                pages: &[1, 10],
                len: 17,
                write_pos: None
            }]
        )
        .is_err());
        assert!(build_plan(
            &l,
            &[BatchSeq {
                pages: &[1],
                len: 0,
                write_pos: None
            }]
        )
        .is_err());
        assert!(build_plan(
            &l,
            &[BatchSeq {
                pages: &[1],
                len: 16,
                write_pos: Some(16)
            }]
        )
        .is_err());
        assert!(build_plan(&l, &[]).is_err());
        assert!(build_plan(
            &l,
            &[BatchSeq {
                pages: &[1],
                len: 16,
                write_pos: Some(15)
            }]
        )
        .is_ok());
    }
}
