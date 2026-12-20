//! Paged attention (f32) that reads K/V **directly from a KVCacheX block pool through a block
//! table**, with no dense gather: one CUDA kernel (`src/kernel.cu`), compiled at run time with
//! NVRTC and launched on the caller's stream.
//!
//! For `n` query positions starting at absolute position `index_pos` and each of `n_heads` heads,
//! it computes causal softmax attention over positions `0 ..= index_pos + i`, with grouped-query
//! heads mapped as `kv_head = head / (n_heads / kv_heads)`. The pool layout is KVCacheX's
//! `BlockLayout` (see [`PoolLayout`]).
//!
//! # Safety boundary
//!
//! This is the only crate in the Candle integration that contains `unsafe` code, and it contains
//! exactly one `unsafe` operation: the kernel launch in [`PagedAttention::forward`]. Before that
//! launch, the safe wrapper checks every quantity the kernel uses to form an address (buffer
//! lengths, layer, head counts, the number of table entries the attended positions need, and that
//! every one of those block ids is inside the pool), uploads the block table itself, and sizes the
//! launch to match the kernel's fixed thread count and shared memory. The argument list mirrors
//! the kernel signature one to one. cudarc records reads and writes on every buffer argument, so a
//! buffer cannot be freed while the kernel may still use it.

use std::sync::{Arc, Mutex};

use cudarc::driver::{
    CudaFunction, CudaSlice, CudaStream, CudaView, CudaViewMut, DriverError, LaunchConfig, PushKernelArg,
};
use cudarc::nvrtc::{CompileOptions, Ptx};

pub mod batch;
pub mod reference;

/// CUDA source of the reference kernel ([`Algorithm::Reference`]).
pub const KERNEL_SRC: &str = include_str!("kernel.cu");
const KERNEL_NAME: &str = "kvx_paged_attention_f32";
/// CUDA source of the split-K kernels ([`Algorithm::SplitK`]).
pub const SPLITK_SRC: &str = include_str!("kernel_splitk.cu");
const SPLITK_NAME: &str = "kvx_paged_attention_splitk_f32";
const SPLITK_F16_NAME: &str = "kvx_paged_attention_splitk_f16";
const SPLITK_I8_NAME: &str = "kvx_paged_attention_splitk_i8";
const COMBINE_NAME: &str = "kvx_splitk_combine_f32";
/// CUDA source of the paged flash prefill ([`PagedAttention::set_flash_prefill`]).
pub const FLASH_SRC: &str = include_str!("kernel_flash.cu");
/// Head dims the flash prefill is compiled for.
pub const FLASH_HEAD_DIMS: [usize; 2] = [64, 128];
/// Query rows per flash block (`KVX_FL_BQ`) and threads per block (`KVX_FL_THREADS`).
const FLASH_BQ: usize = 64;
const FLASH_THREADS: u32 = 128;
const WRITE_F16_NAME: &str = "kvx_write_kv_f16";
const WRITE_I8_NAME: &str = "kvx_write_kv_i8";
/// Must equal `KVX_WR_THREADS` in `kernel_splitk.cu`.
const WRITE_THREADS: u32 = 128;
/// Must equal `KVX_SK_MAX_HPB` in `kernel_splitk.cu`.
pub const SPLITK_MAX_HEADS_PER_BLOCK: usize = 4;
/// Largest head_dim the split-K kernel supports (`KVX_SK_MAX_HEAD_DIM`).
pub const SPLITK_MAX_HEAD_DIM: usize = 256;
/// Most attended positions one split-K call accepts (2^31): keeps every position index and
/// loop increment in the kernel far from u32 wrap-around (Codex review, task 03, P2).
pub const SPLITK_MAX_POSITIONS: usize = 1 << 31;
/// Smallest automatic split (positions per thread block) when the split is chosen automatically.
pub const SPLITK_MIN_CHUNK: usize = 64;

/// Which kernel [`PagedAttention::forward`] launches.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum Algorithm {
    /// `kernel.cu`: one thread block per (query, head), one score per position in shared memory,
    /// at most [`MAX_CONTEXT`] positions. The oracle the other algorithms are tested against.
    #[default]
    Reference,
    /// `kernel_splitk.cu`: positions split across thread blocks, online softmax per warp,
    /// coalesced K/V rows, one block per group of query heads sharing a kv head, and a combine
    /// kernel when there is more than one split. No context ceiling. EXPERIMENTAL: validated
    /// against the reference only where a GPU run says so (see `tests/kernel_gpu.rs`).
    SplitK,
}

impl Algorithm {
    /// Parses `reference` or `splitk` (the names used by benchmark flags and by callers' switches;
    /// KVCacheX itself reads no environment variable).
    pub fn parse(s: &str) -> Option<Self> {
        match s {
            "reference" | "ref" => Some(Self::Reference),
            "splitk" | "split-k" => Some(Self::SplitK),
            _ => None,
        }
    }

    pub fn name(self) -> &'static str {
        match self {
            Self::Reference => "reference",
            Self::SplitK => "splitk",
        }
    }
}

/// How a split-K launch divides work: `hpb` query heads per thread block (a divisor of
/// `n_heads / kv_heads`, at most [`SPLITK_MAX_HEADS_PER_BLOCK`]) and `splits` chunks of `chunk`
/// positions (the last may be shorter; for earlier causal queries, later chunks may be empty).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SplitPlan {
    pub hpb: usize,
    pub chunk: usize,
    pub splits: usize,
}

/// Chooses a [`SplitPlan`]. With `chunk_override` the chunk is that many positions (clamped to
/// `1 ..= positions`). Otherwise the positions are split until about four thread blocks per SM
/// exist, but never into chunks shorter than [`SPLITK_MIN_CHUNK`]. Pure, so it is unit-tested
/// without a GPU.
pub fn plan_split_k(
    n: usize,
    n_heads: usize,
    kv_heads: usize,
    positions: usize,
    sms: usize,
    chunk_override: Option<usize>,
) -> SplitPlan {
    let group = (n_heads / kv_heads.max(1)).max(1);
    let hpb = (1..=SPLITK_MAX_HEADS_PER_BLOCK.min(group))
        .rev()
        .find(|h| group.is_multiple_of(*h))
        .unwrap_or(1);
    let positions = positions.max(1);
    let chunk = match chunk_override {
        Some(c) => c.clamp(1, positions),
        None => {
            let base = (n * (n_heads / hpb)).max(1);
            let wanted = (4 * sms.max(1)).div_ceil(base).max(1);
            positions.div_ceil(wanted).max(SPLITK_MIN_CHUNK).min(positions)
        }
    };
    SplitPlan {
        hpb,
        chunk,
        splits: positions.div_ceil(chunk),
    }
}
/// Must equal `KVX_THREADS` in `kernel.cu`.
const THREADS: u32 = 128;
/// Shared memory a thread block may use without opting in to more (48 KiB on every GPU that
/// CUDA 12 supports). The limit covers static and dynamic shared memory together.
const MAX_SHARED_BYTES: usize = 48 * 1024;
/// Static shared memory `kernel.cu` declares besides the scores: `red[KVX_THREADS]` floats.
const STATIC_SHARED_BYTES: usize = THREADS as usize * 4;
/// Longest context (attended positions, `index_pos + n`) one call supports: the kernel keeps one
/// `f32` score per position in dynamic shared memory, next to its static reduction buffer.
/// Longer contexts are rejected with [`Error::Invalid`] before launch; [`Algorithm::SplitK`] has
/// no such limit.
///
/// (Until 2026-12-08 this was 12288, which ignored the static buffer: the launch at exactly
/// 12288 positions asked for 49,664 bytes and failed with `CUDA_ERROR_INVALID_VALUE` on a T4.)
pub const MAX_CONTEXT: usize = (MAX_SHARED_BYTES - STATIC_SHARED_BYTES) / 4;
// Static + dynamic shared memory at MAX_CONTEXT fits the limit; one more position would not.
const _: () = assert!(MAX_CONTEXT * 4 + STATIC_SHARED_BYTES <= MAX_SHARED_BYTES);
const _: () = assert!((MAX_CONTEXT + 1) * 4 + STATIC_SHARED_BYTES > MAX_SHARED_BYTES);
/// Threads per (query, head) thread block (`KVX_THREADS` in `kernel.cu`).
pub const THREADS_PER_BLOCK: u32 = THREADS;

/// Virtual architectures tried, newest first, when NVRTC cannot target the device's own
/// `compute_XY` (an NVRTC older than the GPU). The driver JIT-compiles older PTX for newer GPUs.
const FALLBACK_ARCHS: [(i32, i32); 11] = [
    (9, 0),
    (8, 9),
    (8, 7),
    (8, 6),
    (8, 0),
    (7, 5),
    (7, 0),
    (6, 1),
    (6, 0),
    (5, 2),
    (5, 0),
];

/// Errors: invalid arguments are rejected before anything reaches the GPU.
#[derive(Debug)]
pub enum Error {
    Invalid(String),
    Compile(String),
    Driver(DriverError),
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Error::Invalid(m) => write!(f, "paged attention: invalid argument: {m}"),
            Error::Compile(m) => write!(f, "paged attention: NVRTC compile failed: {m}"),
            Error::Driver(e) => write!(f, "paged attention: CUDA driver error: {e}"),
        }
    }
}

impl std::error::Error for Error {}

impl From<DriverError> for Error {
    fn from(e: DriverError) -> Self {
        Error::Driver(e)
    }
}

fn invalid(m: impl Into<String>) -> Error {
    Error::Invalid(m.into())
}

/// The shape of a KVCacheX block pool (`kvcachex::BlockLayout`): `num_blocks` blocks, each holding
/// `layers` × (K, V) planes of `block_size` slots × `kv_heads * head_dim` floats.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PoolLayout {
    pub num_blocks: usize,
    pub layers: usize,
    pub block_size: usize,
    pub kv_heads: usize,
    pub head_dim: usize,
}

impl PoolLayout {
    /// `(plane_elems, block_elems, total_elems)`, or an error if a dimension is zero or a size
    /// overflows.
    fn sizes(&self) -> Result<(usize, usize, usize), Error> {
        let dims = [
            self.num_blocks,
            self.layers,
            self.block_size,
            self.kv_heads,
            self.head_dim,
        ];
        if dims.contains(&0) {
            return Err(invalid(format!("pool layout has a zero dimension: {self:?}")));
        }
        let overflow = || invalid(format!("pool layout overflows: {self:?}"));
        let width = self.kv_heads.checked_mul(self.head_dim).ok_or_else(overflow)?;
        let plane = self.block_size.checked_mul(width).ok_or_else(overflow)?;
        let block = plane
            .checked_mul(2)
            .and_then(|x| x.checked_mul(self.layers))
            .ok_or_else(overflow)?;
        let total = block.checked_mul(self.num_blocks).ok_or_else(overflow)?;
        Ok((plane, block, total))
    }
}

/// One attention call: queries for positions `index_pos .. index_pos + n` of one sequence.
#[derive(Debug, Clone, Copy)]
pub struct Query<'a> {
    pub layer: usize,
    pub n_heads: usize,
    /// Absolute position of the first query.
    pub index_pos: usize,
    /// The sequence's block ids in position order (`kvcachex` `BlockId::index`). It must cover
    /// positions `0 .. index_pos + n`.
    pub block_table: &'a [u32],
    /// Usually `1 / sqrt(head_dim)`.
    pub scale: f32,
}

/// A KVCacheX device pool in one of its element formats (`kvcachex::DevicePool`). f16 is IEEE
/// binary16 bits; int8 is `int8-absmax-token-head`: one f32 scale per (block, layer, K/V plane,
/// slot, kv head) vector of `head_dim` values, scale index = element index / head_dim.
#[derive(Debug, Clone, Copy)]
pub enum KvPool<'a> {
    F32(&'a CudaSlice<f32>),
    F16(&'a CudaSlice<u16>),
    Int8 {
        q: &'a CudaSlice<i8>,
        scales: &'a CudaSlice<f32>,
    },
}

/// A writable f16 or int8 pool for [`PagedAttention::write_kv`] (f32 pools are written with
/// plain device copies by KVCacheX itself).
#[derive(Debug)]
pub enum KvPoolMut<'a> {
    /// Only [`batch::BatchDecoder::write`] takes an f32 pool ([`PagedAttention::write_kv`]
    /// rejects it: KVCacheX writes f32 pools with device copies).
    F32(&'a mut CudaSlice<f32>),
    F16(&'a mut CudaSlice<u16>),
    Int8 {
        q: &'a mut CudaSlice<i8>,
        scales: &'a mut CudaSlice<f32>,
    },
}

impl KvPool<'_> {
    /// Elements of the payload (values, not bytes).
    fn elems(&self) -> usize {
        match self {
            KvPool::F32(b) => b.len(),
            KvPool::F16(b) => b.len(),
            KvPool::Int8 { q, .. } => q.len(),
        }
    }

    pub fn format_name(&self) -> &'static str {
        match self {
            KvPool::F32(_) => "f32",
            KvPool::F16(_) => "f16",
            KvPool::Int8 { .. } => "int8",
        }
    }
}

/// PTX per (source, target architecture), compiled once per process.
static PTX_CACHE: Mutex<Vec<(&'static str, String, Ptx)>> = Mutex::new(Vec::new());

fn ptx_for(src: &'static str, arch: &str) -> Result<Ptx, Error> {
    let mut cache = PTX_CACHE.lock().map_err(|_| invalid("PTX cache lock poisoned"))?;
    if let Some((_, _, p)) = cache.iter().find(|(s, a, _)| std::ptr::eq(*s, src) && a == arch) {
        return Ok(p.clone());
    }
    let opts = CompileOptions {
        options: vec![format!("--gpu-architecture={arch}")],
        ..Default::default()
    };
    let ptx = cudarc::nvrtc::compile_ptx_with_opts(src, opts)
        .map_err(|e| Error::Compile(format!("{arch}: {e:?}")))?;
    cache.push((src, arch.to_string(), ptx.clone()));
    Ok(ptx)
}

/// Compiles for the device's own virtual architecture, falling back to older ones that are not
/// newer than the device. Returns the PTX and the architecture it targets.
fn ptx_for_device(src: &'static str, major: i32, minor: i32) -> Result<(Ptx, String), Error> {
    let own = format!("compute_{major}{minor}");
    let first_err = match ptx_for(src, &own) {
        Ok(p) => return Ok((p, own)),
        Err(e) => e,
    };
    for (ma, mi) in FALLBACK_ARCHS {
        if (ma, mi) >= (major, minor) {
            continue;
        }
        let arch = format!("compute_{ma}{mi}");
        if let Ok(p) = ptx_for(src, &arch) {
            return Ok((p, arch));
        }
    }
    Err(first_err)
}

/// The compiled kernel plus a device copy of the most recent block table, on one stream.
pub struct PagedAttention {
    stream: Arc<CudaStream>,
    algorithm: Algorithm,
    func: CudaFunction,
    /// Split-K only: the combine kernel.
    combine: Option<CudaFunction>,
    /// Split-K only: the f16 and int8 attention kernels and the f16/int8 write kernels.
    func_f16: Option<CudaFunction>,
    func_i8: Option<CudaFunction>,
    write_f16: Option<CudaFunction>,
    write_i8: Option<CudaFunction>,
    sms: usize,
    chunk_override: Option<usize>,
    /// Split-K partials, grown on demand: (m, l) pairs and accumulators.
    part_ml: Option<CudaSlice<f32>>,
    part_acc: Option<CudaSlice<f32>>,
    last_plan: Option<SplitPlan>,
    arch: String,
    /// Compute capability of the stream's device.
    cc: (i32, i32),
    /// Flash prefill kernels `[f32, f16, int8][d64, d128]` when enabled.
    flash: Option<[[CudaFunction; 2]; 3]>,
    flash_calls: usize,
    table: Option<CudaSlice<u32>>,
    /// Host copy of what `table` currently holds (its first `uploaded.len()` entries).
    uploaded: Vec<u32>,
    uploads: usize,
}

impl std::fmt::Debug for PagedAttention {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("PagedAttention")
            .field("table_capacity", &self.table.as_ref().map(CudaSlice::len))
            .field("uploads", &self.uploads)
            .field("algorithm", &self.algorithm)
            .field("arch", &self.arch)
            .finish_non_exhaustive()
    }
}

impl PagedAttention {
    /// Compiles (once per process and architecture) and loads the kernel for the device of
    /// `stream`. Launches go to `stream`, so they are ordered with the caller's other work on it.
    pub fn new(stream: Arc<CudaStream>) -> Result<Self, Error> {
        Self::with_algorithm(stream, Algorithm::Reference)
    }

    /// Like [`Self::new`], launching `algorithm`'s kernel.
    pub fn with_algorithm(stream: Arc<CudaStream>, algorithm: Algorithm) -> Result<Self, Error> {
        let ctx = stream.context().clone();
        let (major, minor) = ctx.compute_capability()?;
        let src = match algorithm {
            Algorithm::Reference => KERNEL_SRC,
            Algorithm::SplitK => SPLITK_SRC,
        };
        let (ptx, arch) = ptx_for_device(src, major, minor)?;
        let module = ctx.load_module(ptx)?;
        let (func, combine) = match algorithm {
            Algorithm::Reference => (module.load_function(KERNEL_NAME)?, None),
            Algorithm::SplitK => (
                module.load_function(SPLITK_NAME)?,
                Some(module.load_function(COMBINE_NAME)?),
            ),
        };
        let extra = |name: &str| -> Result<Option<CudaFunction>, Error> {
            match algorithm {
                Algorithm::Reference => Ok(None),
                Algorithm::SplitK => Ok(Some(module.load_function(name)?)),
            }
        };
        let (func_f16, func_i8) = (extra(SPLITK_F16_NAME)?, extra(SPLITK_I8_NAME)?);
        let (write_f16, write_i8) = (extra(WRITE_F16_NAME)?, extra(WRITE_I8_NAME)?);
        let sms = ctx
            .attribute(cudarc::driver::sys::CUdevice_attribute::CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT)?
            .max(1) as usize;
        Ok(Self {
            stream,
            algorithm,
            func,
            combine,
            func_f16,
            func_i8,
            write_f16,
            write_i8,
            sms,
            chunk_override: None,
            part_ml: None,
            part_acc: None,
            last_plan: None,
            arch,
            cc: (major, minor),
            flash: None,
            flash_calls: 0,
            table: None,
            uploaded: Vec::new(),
            uploads: 0,
        })
    }

    /// Turns the paged flash prefill on or off (default off). When on, a call with more than one
    /// query row and head_dim 64 or 128 runs `kernel_flash.cu` instead of this object's algorithm:
    /// tensor cores over K/V tiles read through the block table and converted to f16 as they load
    /// (f32 pools are rounded to f16, int8 pools dequantized), so its results carry f16 rounding
    /// (about 2e-3 x max|V|) where the split-K kernels keep f32 arithmetic. Single-row calls
    /// (decode) are unaffected. Needs compute capability 7.5+; the module is compiled here.
    pub fn set_flash_prefill(&mut self, on: bool) -> Result<(), Error> {
        if !on {
            self.flash = None;
            return Ok(());
        }
        if self.flash.is_some() {
            return Ok(());
        }
        if self.cc < (7, 5) {
            return Err(invalid(format!(
                "flash prefill needs compute capability 7.5+ (mma.sync), device has {}.{}",
                self.cc.0, self.cc.1
            )));
        }
        let ctx = self.stream.context().clone();
        let (ptx, _) = ptx_for_device(FLASH_SRC, self.cc.0, self.cc.1)?;
        let m = ctx.load_module(ptx)?;
        let f = |n: &str| m.load_function(n);
        self.flash = Some([
            [f("kvx_flash_prefill_f32_d64")?, f("kvx_flash_prefill_f32_d128")?],
            [f("kvx_flash_prefill_f16_d64")?, f("kvx_flash_prefill_f16_d128")?],
            [f("kvx_flash_prefill_i8_d64")?, f("kvx_flash_prefill_i8_d128")?],
        ]);
        Ok(())
    }

    /// Whether the flash prefill is on.
    pub fn flash_prefill(&self) -> bool {
        self.flash.is_some()
    }

    /// Number of calls served by the flash prefill so far.
    pub fn flash_calls(&self) -> usize {
        self.flash_calls
    }

    /// The NVRTC virtual architecture the kernel was compiled for (for example `compute_75`).
    /// It differs from the device's own only when NVRTC is older than the GPU.
    pub fn ptx_arch(&self) -> &str {
        &self.arch
    }

    /// The stream launches are queued on.
    pub fn stream(&self) -> &Arc<CudaStream> {
        &self.stream
    }

    /// The kernel this object launches.
    pub fn algorithm(&self) -> Algorithm {
        self.algorithm
    }

    /// Split-K only: fixes the positions per split (benchmark sweeps); `None` restores the
    /// automatic choice of [`plan_split_k`].
    pub fn set_split_chunk(&mut self, chunk: Option<usize>) {
        self.chunk_override = chunk.filter(|&c| c > 0);
    }

    /// Split-K only: the plan of the most recent launch.
    pub fn last_plan(&self) -> Option<SplitPlan> {
        self.last_plan
    }

    /// Streaming multiprocessors of the device (used by the automatic split).
    pub fn sm_count(&self) -> usize {
        self.sms
    }

    /// Number of block-table uploads so far (a table equal to the previous one is not re-sent).
    pub fn table_uploads(&self) -> usize {
        self.uploads
    }

    /// Writes attention output for `q` (`[n, n_heads, head_dim]`, contiguous) into `out` (same
    /// shape), reading K/V of layer `query.layer` from `pool` through `query.block_table`.
    /// Everything is queued on this object's stream; nothing is synchronized.
    pub fn forward(
        &mut self,
        pool: &CudaSlice<f32>,
        layout: &PoolLayout,
        query: &Query<'_>,
        q: &CudaView<'_, f32>,
        out: &mut CudaViewMut<'_, f32>,
    ) -> Result<(), Error> {
        self.forward_pool(KvPool::F32(pool), layout, query, q, out)
    }

    /// [`Self::forward`] over a pool in any format. f16 and int8 pools need
    /// [`Algorithm::SplitK`]: the kernel dequantizes K/V in registers as it loads them.
    pub fn forward_pool(
        &mut self,
        pool: KvPool<'_>,
        layout: &PoolLayout,
        query: &Query<'_>,
        q: &CudaView<'_, f32>,
        out: &mut CudaViewMut<'_, f32>,
    ) -> Result<(), Error> {
        // ---- Validation: after this block, every address the kernel forms is in bounds. ----
        let (plane, block_elems, total) = layout.sizes()?;
        if pool.elems() != total {
            return Err(invalid(format!(
                "{} pool has {} elements, layout needs {total}",
                pool.format_name(),
                pool.elems()
            )));
        }
        if let KvPool::Int8 { scales, .. } = &pool {
            if scales.len() != total / layout.head_dim {
                return Err(invalid(format!(
                    "int8 pool has {} scales, layout needs {}",
                    scales.len(),
                    total / layout.head_dim
                )));
            }
        }
        if !matches!(pool, KvPool::F32(_)) && self.algorithm != Algorithm::SplitK {
            return Err(invalid(format!(
                "a {} pool needs the split-K algorithm (the reference kernel is f32-only)",
                pool.format_name()
            )));
        }
        if !query.scale.is_finite() {
            return Err(invalid(format!("scale {} is not finite", query.scale)));
        }
        if query.layer >= layout.layers {
            return Err(invalid(format!("layer {} >= {}", query.layer, layout.layers)));
        }
        if query.n_heads == 0 || !query.n_heads.is_multiple_of(layout.kv_heads) {
            return Err(invalid(format!(
                "n_heads {} must be a non-zero multiple of kv_heads {}",
                query.n_heads, layout.kv_heads
            )));
        }
        let row = query.n_heads * layout.head_dim;
        if q.is_empty() || !q.len().is_multiple_of(row) {
            return Err(invalid(format!(
                "q has {} elements, not a multiple of {row}",
                q.len()
            )));
        }
        if out.len() != q.len() {
            return Err(invalid(format!(
                "out has {} elements, q has {}",
                out.len(),
                q.len()
            )));
        }
        let n = q.len() / row;
        let positions = query
            .index_pos
            .checked_add(n)
            .ok_or_else(|| invalid("index_pos + n overflows"))?;
        let need = positions.div_ceil(layout.block_size);
        let table = query.block_table.get(..need).ok_or_else(|| {
            invalid(format!(
                "block table has {} entries, {positions} positions need {need}",
                query.block_table.len()
            ))
        })?;
        if let Some(bad) = table.iter().find(|&&b| b as usize >= layout.num_blocks) {
            return Err(invalid(format!(
                "block id {bad} >= pool size {}",
                layout.num_blocks
            )));
        }
        if self.algorithm == Algorithm::Reference && positions > MAX_CONTEXT {
            return Err(invalid(format!(
                "{positions} positions exceed the kernel's limit of {MAX_CONTEXT} \
                 (one f32 score per position in {MAX_SHARED_BYTES} bytes of shared memory)"
            )));
        }
        if self.algorithm == Algorithm::SplitK && positions > SPLITK_MAX_POSITIONS {
            return Err(invalid(format!(
                "{positions} positions exceed the split-K kernel's limit of {SPLITK_MAX_POSITIONS}"
            )));
        }
        if self.algorithm == Algorithm::SplitK && layout.head_dim > SPLITK_MAX_HEAD_DIM {
            return Err(invalid(format!(
                "head_dim {} exceeds the split-K kernel's limit of {SPLITK_MAX_HEAD_DIM}",
                layout.head_dim
            )));
        }
        let shared = positions * 4;
        let grid = n
            .checked_mul(query.n_heads)
            .filter(|&g| g <= i32::MAX as usize)
            .ok_or_else(|| invalid("too many (query, head) pairs for one launch"))?;
        let as_u32 =
            |x: usize, what: &str| u32::try_from(x).map_err(|_| invalid(format!("{what} {x} exceeds u32")));
        let (n_heads, kv_heads, head_dim) = (
            as_u32(query.n_heads, "n_heads")?,
            as_u32(layout.kv_heads, "kv_heads")?,
            as_u32(layout.head_dim, "head_dim")?,
        );
        let (block_size, layer) = (
            as_u32(layout.block_size, "block_size")?,
            as_u32(query.layer, "layer")?,
        );
        let index_pos = as_u32(query.index_pos, "index_pos")?;
        // The kernel forms absolute positions as u32 (index_pos + i + 1).
        as_u32(positions, "positions")?;
        let (block_elems, plane) = (block_elems as u64, plane as u64);
        let scale = query.scale;

        // ---- Block table: upload the needed prefix unless the device already holds it. ----
        self.upload_table(table)?;
        let dev_table = self
            .table
            .as_ref()
            .ok_or_else(|| invalid("block table buffer missing"))?;

        if let Some(funcs) = self.flash.as_ref() {
            if n > 1 && FLASH_HEAD_DIMS.contains(&layout.head_dim) {
                if query.n_heads > 65_535 {
                    return Err(invalid("flash prefill: n_heads exceeds the grid's y limit"));
                }
                let fmt = match pool {
                    KvPool::F32(_) => 0,
                    KvPool::F16(_) => 1,
                    KvPool::Int8 { .. } => 2,
                };
                let func = &funcs[fmt][usize::from(layout.head_dim == 128)];
                let n32 = as_u32(n, "n")?;
                let scale_log2 = scale * std::f32::consts::LOG2_E;
                let cfg = LaunchConfig {
                    grid_dim: (as_u32(n.div_ceil(FLASH_BQ), "query tiles")?, n_heads, 1),
                    block_dim: (FLASH_THREADS, 1, 1),
                    shared_mem_bytes: 0,
                };
                let mut launch = self.stream.launch_builder(func);
                launch.arg(q);
                match &pool {
                    KvPool::F32(p) => launch.arg(*p).arg(*p),
                    KvPool::F16(p) => launch.arg(*p).arg(*p),
                    KvPool::Int8 { q: payload, scales } => launch.arg(*payload).arg(*scales),
                };
                launch
                    .arg(dev_table)
                    .arg(&mut *out)
                    .arg(&n_heads)
                    .arg(&kv_heads)
                    .arg(&n32)
                    .arg(&index_pos)
                    .arg(&block_size)
                    .arg(&block_elems)
                    .arg(&plane)
                    .arg(&layer)
                    .arg(&scale_log2);
                // SAFETY: arguments match `kvx_flash_prefill_{f32,f16,i8}_d{64,128}` in
                // kernel_flash.cu (pool as void*, then the scale pointer, which only the int8 entry
                // reads; f32/f16 pass the payload again as a never-read placeholder). The validation
                // above bounds every address the kernel forms: it reads q / writes out rows < n of
                // n_heads * head_dim (lengths checked), table entries for positions < index_pos + n
                // (uploaded, each < num_blocks), pool elements inside those blocks for layer < layers
                // and kv heads < kv_heads (pool length = layout total, checked), and for int8 the scale
                // at element index / head_dim (scale count = total / head_dim, checked). head_dim is 64
                // or 128 (the compiled tile sizes) and the device is sm_75+ (checked when enabled).
                #[allow(unsafe_code)]
                let _timing_events = unsafe { launch.launch(cfg) }?;
                self.flash_calls += 1;
                return Ok(());
            }
        }
        if self.algorithm == Algorithm::SplitK {
            let plan = plan_split_k(
                n,
                query.n_heads,
                layout.kv_heads,
                positions,
                self.sms,
                self.chunk_override,
            );
            return self.launch_split_k(
                plan,
                SplitArgs {
                    n,
                    n_heads,
                    kv_heads,
                    head_dim,
                    block_size,
                    block_elems,
                    plane,
                    layer,
                    index_pos,
                    scale,
                },
                pool,
                q,
                out,
            );
        }
        let KvPool::F32(pool) = pool else {
            return Err(invalid("reference kernel needs an f32 pool"));
        };
        let cfg = LaunchConfig {
            grid_dim: (grid as u32, 1, 1),
            block_dim: (THREADS, 1, 1),
            shared_mem_bytes: shared as u32,
        };
        let mut launch = self.stream.launch_builder(&self.func);
        launch
            .arg(q)
            .arg(pool)
            .arg(dev_table)
            .arg(out)
            .arg(&n_heads)
            .arg(&kv_heads)
            .arg(&head_dim)
            .arg(&block_size)
            .arg(&block_elems)
            .arg(&plane)
            .arg(&layer)
            .arg(&index_pos)
            .arg(&scale);
        // SAFETY: the arguments above match `kvx_paged_attention_f32` in kernel.cu in order and
        // type (f32/u32 pointers, u32/u64/f32 scalars). The validation above guarantees in-bounds
        // access: `pool.len()` equals the layout's total; every table entry the kernel reads
        // (`t / block_size` for `t < positions`) was uploaded and is `< num_blocks`, so each K/V
        // address is inside its block; q and out hold exactly `n * n_heads * head_dim` floats,
        // which bounds every q/out index; shared memory holds `positions` floats, which bounds
        // every score index; and the block has `THREADS` threads, matching `KVX_THREADS`.
        // Scalars live until `launch` returns, and cudarc records the buffer reads/writes so none
        // can be freed before the kernel finishes.
        #[allow(unsafe_code)]
        let _timing_events = unsafe { launch.launch(cfg) }?;
        Ok(())
    }

    /// Makes the device block table hold `table` (its first `table.len()` entries), uploading only
    /// when it differs from what the device already has. Callers validate `table` first.
    fn upload_table(&mut self, table: &[u32]) -> Result<(), Error> {
        let need = table.len();
        if self.table.as_ref().is_none_or(|t| t.len() < need) {
            self.table = Some(self.stream.alloc_zeros::<u32>(need.max(64))?);
            self.uploaded.clear();
        }
        let dev_table = self
            .table
            .as_mut()
            .ok_or_else(|| invalid("block table buffer missing"))?;
        if self.uploaded.get(..need) != Some(table) {
            // Forget the cached copy first: if the upload fails, the device table is unknown.
            self.uploaded.clear();
            let mut dst = dev_table.slice_mut(..need);
            self.stream.memcpy_htod(table, &mut dst)?;
            self.uploaded.extend_from_slice(table);
            self.uploads += 1;
        }
        Ok(())
    }

    /// Writes K and V rows of `n = k.len() / (kv_heads * head_dim)` consecutive positions starting
    /// at absolute position `pos0` (f32, `[n, kv_heads * head_dim]`, contiguous, on the device)
    /// into layer `layer` of an f16 or int8 pool, through `block_table` (the sequence's block ids
    /// in position order, covering positions `0 .. pos0 + n`). One launch; queued on this
    /// object's stream, nothing synchronized. f16 rounds to nearest even (values beyond binary16
    /// range become +-inf, where KVCacheX's host codec would reject them); int8 uses the
    /// `int8-absmax-token-head` rule bit for bit (finite inputs). Split-K objects only.
    #[allow(clippy::too_many_arguments)]
    pub fn write_kv(
        &mut self,
        pool: KvPoolMut<'_>,
        layout: &PoolLayout,
        layer: usize,
        pos0: usize,
        block_table: &[u32],
        k: &CudaView<'_, f32>,
        v: &CudaView<'_, f32>,
    ) -> Result<(), Error> {
        let (plane, block_elems, total) = layout.sizes()?;
        let width = layout.kv_heads * layout.head_dim;
        let elems = match &pool {
            KvPoolMut::F32(_) => {
                return Err(invalid(
                    "write_kv takes f16/int8 pools; KVCacheX writes f32 pools with device copies",
                ))
            }
            KvPoolMut::F16(b) => b.len(),
            KvPoolMut::Int8 { q, scales } => {
                if scales.len() != total / layout.head_dim {
                    return Err(invalid(format!(
                        "int8 pool has {} scales, layout needs {}",
                        scales.len(),
                        total / layout.head_dim
                    )));
                }
                q.len()
            }
        };
        if elems != total {
            return Err(invalid(format!(
                "pool has {elems} elements, layout needs {total}"
            )));
        }
        if layer >= layout.layers {
            return Err(invalid(format!("layer {layer} >= {}", layout.layers)));
        }
        if k.len() != v.len() || k.is_empty() || !k.len().is_multiple_of(width) {
            return Err(invalid(format!(
                "k/v have {}/{} elements; need equal non-zero multiples of {width}",
                k.len(),
                v.len()
            )));
        }
        let n = k.len() / width;
        let positions = pos0.checked_add(n).ok_or_else(|| invalid("pos0 + n overflows"))?;
        let need = positions.div_ceil(layout.block_size);
        let table = block_table.get(..need).ok_or_else(|| {
            invalid(format!(
                "block table has {} entries, {positions} positions need {need}",
                block_table.len()
            ))
        })?;
        if let Some(bad) = table.iter().find(|&&b| b as usize >= layout.num_blocks) {
            return Err(invalid(format!(
                "block id {bad} >= pool size {}",
                layout.num_blocks
            )));
        }
        let as_u32 =
            |x: usize, what: &str| u32::try_from(x).map_err(|_| invalid(format!("{what} {x} exceeds u32")));
        as_u32(positions, "positions")?;
        let (n32, pos32, width32) = (as_u32(n, "n")?, as_u32(pos0, "pos0")?, as_u32(width, "width")?);
        let (kvh, hd) = (
            as_u32(layout.kv_heads, "kv_heads")?,
            as_u32(layout.head_dim, "head_dim")?,
        );
        let (bs, layer32) = (as_u32(layout.block_size, "block_size")?, as_u32(layer, "layer")?);
        let (block_elems, plane) = (block_elems as u64, plane as u64);
        self.upload_table(table)?;
        let dev_table = self
            .table
            .as_ref()
            .ok_or_else(|| invalid("block table buffer missing"))?;
        match pool {
            KvPoolMut::F32(_) => return Err(invalid("f32 pool on the f16/int8 write path")),
            KvPoolMut::F16(buf) => {
                let func = self
                    .write_f16
                    .as_ref()
                    .ok_or_else(|| invalid("write kernels need split-K"))?;
                let blocks = (n * width).div_ceil(256).clamp(1, 4096) as u32;
                let cfg = LaunchConfig {
                    grid_dim: (blocks, 1, 1),
                    block_dim: (256, 1, 1),
                    shared_mem_bytes: 0,
                };
                let mut launch = self.stream.launch_builder(func);
                launch
                    .arg(k)
                    .arg(v)
                    .arg(buf)
                    .arg(dev_table)
                    .arg(&n32)
                    .arg(&pos32)
                    .arg(&width32)
                    .arg(&bs)
                    .arg(&block_elems)
                    .arg(&plane)
                    .arg(&layer32);
                // SAFETY: arguments match `kvx_write_kv_f16` in order and type. Every element index
                // idx < n * width reads k/v in bounds (both hold n * width floats); every position
                // t = pos0 + idx / width < positions has an uploaded table entry < num_blocks, so
                // the destination (block, layer, K or V plane, slot, element) is inside the pool,
                // whose length was checked against the layout. Grid-stride loop: any grid size.
                #[allow(unsafe_code)]
                let _timing_events = unsafe { launch.launch(cfg) }?;
            }
            KvPoolMut::Int8 { q, scales } => {
                let func = self
                    .write_i8
                    .as_ref()
                    .ok_or_else(|| invalid("write kernels need split-K"))?;
                let warps = n * layout.kv_heads * 2;
                let blocks = (warps * 32).div_ceil(WRITE_THREADS as usize).clamp(1, 4096) as u32;
                let cfg = LaunchConfig {
                    grid_dim: (blocks, 1, 1),
                    block_dim: (WRITE_THREADS, 1, 1),
                    shared_mem_bytes: 0,
                };
                let mut launch = self.stream.launch_builder(func);
                launch
                    .arg(k)
                    .arg(v)
                    .arg(q)
                    .arg(scales)
                    .arg(dev_table)
                    .arg(&n32)
                    .arg(&pos32)
                    .arg(&kvh)
                    .arg(&hd)
                    .arg(&bs)
                    .arg(&block_elems)
                    .arg(&plane)
                    .arg(&layer32);
                // SAFETY: arguments match `kvx_write_kv_i8` in order and type. One warp per (position
                // i < n, kv head, plane): its source vector lies inside k/v (n * width floats); its
                // destination vector (table entry for t = pos0 + i < positions, validated < num_blocks)
                // lies inside the payload (length checked), and its scale index = destination /
                // head_dim is inside `scales` (length total / head_dim, checked). The block size is a
                // multiple of 32, so warps are whole (the shuffle needs all 32 lanes).
                #[allow(unsafe_code)]
                let _timing_events = unsafe { launch.launch(cfg) }?;
            }
        }
        Ok(())
    }

    /// Split-K launch: the attention kernel over `plan.splits` chunks, then (with more than one
    /// split) the combine kernel. Arguments were validated by [`Self::forward`].
    fn launch_split_k(
        &mut self,
        plan: SplitPlan,
        a: SplitArgs,
        pool: KvPool<'_>,
        q: &CudaView<'_, f32>,
        out: &mut CudaViewMut<'_, f32>,
    ) -> Result<(), Error> {
        let as_u32 =
            |x: usize, what: &str| u32::try_from(x).map_err(|_| invalid(format!("{what} {x} exceeds u32")));
        let rows = a.n * a.n_heads as usize;
        let groups = a.n * (a.n_heads as usize / plan.hpb);
        let grid_x = as_u32(groups, "thread blocks")?;
        if grid_x > i32::MAX as u32 || plan.splits > 65_535 || rows > i32::MAX as usize {
            return Err(invalid(format!("split-K grid too large: {plan:?}, {rows} rows")));
        }
        let ml_len = rows
            .checked_mul(plan.splits)
            .and_then(|x| x.checked_mul(2))
            .ok_or_else(|| invalid("split-K partials overflow"))?;
        let acc_len = rows
            .checked_mul(plan.splits)
            .and_then(|x| x.checked_mul(a.head_dim as usize))
            .ok_or_else(|| invalid("split-K partials overflow"))?;
        if self.part_ml.as_ref().is_none_or(|b| b.len() < ml_len) {
            self.part_ml = Some(self.stream.alloc_zeros::<f32>(ml_len.max(2))?);
        }
        if self.part_acc.as_ref().is_none_or(|b| b.len() < acc_len) {
            self.part_acc = Some(self.stream.alloc_zeros::<f32>(acc_len.max(1))?);
        }
        let (hpb, chunk, splits) = (
            as_u32(plan.hpb, "hpb")?,
            as_u32(plan.chunk, "chunk")?,
            as_u32(plan.splits, "splits")?,
        );
        let table = self
            .table
            .as_ref()
            .ok_or_else(|| invalid("block table buffer missing"))?;
        let part_ml = self
            .part_ml
            .as_mut()
            .ok_or_else(|| invalid("split-K buffer missing"))?;
        let part_acc = self
            .part_acc
            .as_mut()
            .ok_or_else(|| invalid("split-K buffer missing"))?;
        let cfg = LaunchConfig {
            grid_dim: (grid_x, splits, 1),
            block_dim: (THREADS, 1, 1),
            shared_mem_bytes: 0,
        };
        let func = match pool {
            KvPool::F32(_) => &self.func,
            KvPool::F16(_) => self
                .func_f16
                .as_ref()
                .ok_or_else(|| invalid("f16 kernel missing"))?,
            KvPool::Int8 { .. } => self
                .func_i8
                .as_ref()
                .ok_or_else(|| invalid("int8 kernel missing"))?,
        };
        let mut launch = self.stream.launch_builder(func);
        launch.arg(q);
        match &pool {
            KvPool::F32(p) => launch.arg(*p),
            KvPool::F16(p) => launch.arg(*p),
            KvPool::Int8 { q: payload, scales } => launch.arg(*payload).arg(*scales),
        };
        launch
            .arg(table)
            .arg(&mut *out)
            .arg(&mut *part_acc)
            .arg(&mut *part_ml)
            .arg(&a.n_heads)
            .arg(&a.kv_heads)
            .arg(&a.head_dim)
            .arg(&a.block_size)
            .arg(&a.block_elems)
            .arg(&a.plane)
            .arg(&a.layer)
            .arg(&a.index_pos)
            .arg(&hpb)
            .arg(&chunk)
            .arg(&splits)
            .arg(&a.scale);
        // SAFETY: the arguments match `kvx_paged_attention_splitk_{f32,f16,i8}` in kernel_splitk.cu
        // in order and type (the int8 entry takes the scale buffer after the payload; the f16
        // payload is u16 bits, the int8 payload i8). `forward_pool` checked that the payload has
        // the layout's element count and, for int8, that there is one scale per head_dim elements,
        // so every scale index (element index / head_dim) is in bounds too. `forward` validated the pool size, layer, head counts, head_dim (at
        // most KVX_SK_MAX_HEAD_DIM) and every table entry for the attended positions, so every
        // K/V address is in bounds; `plan_split_k` makes hpb a divisor of n_heads / kv_heads that
        // is at most KVX_SK_MAX_HPB, so every head index is < n_heads; positions are only read for
        // t < index_pos + i + 1 <= positions; q and out hold n * n_heads * head_dim floats;
        // part_acc/part_ml hold at least rows * splits * head_dim and rows * splits * 2 floats,
        // indexed by row < rows and split < splits; shared memory is static; the block has
        // THREADS = KVX_SK_THREADS threads. cudarc records the buffer reads/writes.
        #[allow(unsafe_code)]
        let _timing_events = unsafe { launch.launch(cfg) }?;
        if plan.splits > 1 {
            let combine = self
                .combine
                .as_ref()
                .ok_or_else(|| invalid("split-K combine kernel missing"))?;
            let part_ml = self
                .part_ml
                .as_ref()
                .ok_or_else(|| invalid("split-K buffer missing"))?;
            let part_acc = self
                .part_acc
                .as_ref()
                .ok_or_else(|| invalid("split-K buffer missing"))?;
            let cfg = LaunchConfig {
                grid_dim: (as_u32(rows, "rows")?, 1, 1),
                block_dim: (THREADS, 1, 1),
                shared_mem_bytes: 0,
            };
            let mut launch = self.stream.launch_builder(combine);
            launch
                .arg(part_acc)
                .arg(part_ml)
                .arg(&mut *out)
                .arg(&a.head_dim)
                .arg(&splits);
            // SAFETY: the arguments match `kvx_splitk_combine_f32` in order and type. The grid has
            // one block per row < rows; part_ml/part_acc hold rows * splits * 2 and
            // rows * splits * head_dim floats, all written by the launch above (every split block
            // writes its row's partial, empty splits included); out holds rows * head_dim floats.
            #[allow(unsafe_code)]
            let _timing_events = unsafe { launch.launch(cfg) }?;
        }
        self.last_plan = Some(plan);
        Ok(())
    }
}

/// Validated scalar arguments of one split-K launch.
#[derive(Debug, Clone, Copy)]
struct SplitArgs {
    n: usize,
    n_heads: u32,
    kv_heads: u32,
    head_dim: u32,
    block_size: u32,
    block_elems: u64,
    plane: u64,
    layer: u32,
    index_pos: u32,
    scale: f32,
}

#[cfg(test)]
mod plan_tests {
    use super::*;

    #[test]
    fn reference_launch_at_max_context_fits_the_shared_memory_limit() {
        // The budget itself is checked at compile time next to MAX_CONTEXT; this ties it to the
        // kernel source the budget assumes.
        assert!(KERNEL_SRC.contains("__shared__ float red[KVX_THREADS];"));
        assert!(KERNEL_SRC.contains("#define KVX_THREADS 128"));
    }

    #[test]
    fn split_plans_cover_every_position_with_valid_head_groups() {
        for (nh, kvh) in [(4, 4), (15, 5), (32, 8), (8, 1), (6, 2), (32, 1), (12, 4), (9, 3)] {
            for n in [1, 3, 64] {
                for positions in [1, 2, 63, 64, 65, 513, 1985, 12_289, 100_000] {
                    if positions < n {
                        continue;
                    }
                    for sms in [1, 36, 40, 132] {
                        for over in [None, Some(1), Some(7), Some(usize::MAX)] {
                            let p = plan_split_k(n, nh, kvh, positions, sms, over);
                            let g = nh / kvh;
                            assert!(p.hpb >= 1 && p.hpb <= SPLITK_MAX_HEADS_PER_BLOCK, "{p:?}");
                            assert!(g % p.hpb == 0 && nh % p.hpb == 0, "{p:?}");
                            assert!(p.chunk >= 1 && p.chunk <= positions, "{p:?}");
                            assert!(p.splits * p.chunk >= positions, "{p:?}");
                            assert!((p.splits - 1) * p.chunk < positions, "{p:?}");
                            if over.is_none() {
                                assert!(p.chunk >= SPLITK_MIN_CHUNK.min(positions), "{p:?}");
                                assert!(p.splits <= 65_535, "{p:?}");
                            }
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn decode_on_a_small_model_is_split_to_fill_the_gpu() {
        // SmolLM2-360M: 15 heads, 5 kv heads -> 3 heads per block, 5 blocks per query.
        let p = plan_split_k(1, 15, 5, 2048, 36, None);
        assert_eq!(p.hpb, 3);
        assert!(5 * p.splits >= 4 * 36 || p.chunk == SPLITK_MIN_CHUNK, "{p:?}");
        // Large prefill batches need no split.
        assert_eq!(plan_split_k(512, 15, 5, 512, 36, None).splits, 1);
        // Algorithm names round-trip.
        for a in [Algorithm::Reference, Algorithm::SplitK] {
            assert_eq!(Algorithm::parse(a.name()), Some(a));
        }
    }
}
