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

pub mod reference;

/// CUDA source of the kernel.
pub const KERNEL_SRC: &str = include_str!("kernel.cu");
const KERNEL_NAME: &str = "kvx_paged_attention_f32";
/// Must equal `KVX_THREADS` in `kernel.cu`.
const THREADS: u32 = 128;
/// Shared memory the kernel may use for scores without opting in to more (48 KiB on every GPU
/// that CUDA 12 supports).
const MAX_SHARED_BYTES: usize = 48 * 1024;
/// Longest context (attended positions, `index_pos + n`) one call supports: the kernel keeps one
/// `f32` score per position in shared memory. Longer contexts are rejected with
/// [`Error::Invalid`] before launch (no split-K / online softmax yet).
pub const MAX_CONTEXT: usize = MAX_SHARED_BYTES / 4;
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

/// PTX per target architecture, compiled once per process.
static PTX_CACHE: Mutex<Vec<(String, Ptx)>> = Mutex::new(Vec::new());

fn ptx_for(arch: &str) -> Result<Ptx, Error> {
    let mut cache = PTX_CACHE.lock().map_err(|_| invalid("PTX cache lock poisoned"))?;
    if let Some((_, p)) = cache.iter().find(|(a, _)| a == arch) {
        return Ok(p.clone());
    }
    let opts = CompileOptions {
        options: vec![format!("--gpu-architecture={arch}")],
        ..Default::default()
    };
    let ptx = cudarc::nvrtc::compile_ptx_with_opts(KERNEL_SRC, opts)
        .map_err(|e| Error::Compile(format!("{arch}: {e:?}")))?;
    cache.push((arch.to_string(), ptx.clone()));
    Ok(ptx)
}

/// Compiles for the device's own virtual architecture, falling back to older ones that are not
/// newer than the device. Returns the PTX and the architecture it targets.
fn ptx_for_device(major: i32, minor: i32) -> Result<(Ptx, String), Error> {
    let own = format!("compute_{major}{minor}");
    let first_err = match ptx_for(&own) {
        Ok(p) => return Ok((p, own)),
        Err(e) => e,
    };
    for (ma, mi) in FALLBACK_ARCHS {
        if (ma, mi) >= (major, minor) {
            continue;
        }
        let arch = format!("compute_{ma}{mi}");
        if let Ok(p) = ptx_for(&arch) {
            return Ok((p, arch));
        }
    }
    Err(first_err)
}

/// The compiled kernel plus a device copy of the most recent block table, on one stream.
pub struct PagedAttention {
    stream: Arc<CudaStream>,
    func: CudaFunction,
    arch: String,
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
            .field("arch", &self.arch)
            .finish_non_exhaustive()
    }
}

impl PagedAttention {
    /// Compiles (once per process and architecture) and loads the kernel for the device of
    /// `stream`. Launches go to `stream`, so they are ordered with the caller's other work on it.
    pub fn new(stream: Arc<CudaStream>) -> Result<Self, Error> {
        let ctx = stream.context().clone();
        let (major, minor) = ctx.compute_capability()?;
        let (ptx, arch) = ptx_for_device(major, minor)?;
        let module = ctx.load_module(ptx)?;
        let func = module.load_function(KERNEL_NAME)?;
        Ok(Self {
            stream,
            func,
            arch,
            table: None,
            uploaded: Vec::new(),
            uploads: 0,
        })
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
        // ---- Validation: after this block, every address the kernel forms is in bounds. ----
        let (plane, block_elems, total) = layout.sizes()?;
        if pool.len() != total {
            return Err(invalid(format!(
                "pool has {} elements, layout needs {total}",
                pool.len()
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
        if positions > MAX_CONTEXT {
            return Err(invalid(format!(
                "{positions} positions exceed the kernel's limit of {MAX_CONTEXT} \
                 (one f32 score per position in {MAX_SHARED_BYTES} bytes of shared memory)"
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
        let dev_table = self
            .table
            .as_ref()
            .ok_or_else(|| invalid("block table buffer missing"))?;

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
}
