//! Append-only segmented asynchronous disk tier for prefix blocks that survive restarts.
//!
//! # Design (upgraded from `v0.6-persist` ADR-0009)
//!
//! * **Asynchronous append-only segments (`<id>.kv` + `<id>.idx`)**: [`PagedKvCache::persist`]
//!   copies full computed blocks into a bounded queue and returns immediately; one background
//!   writer thread computes 128-bit memory-speed checksums and appends K/V before its framed
//!   index record. No per-block `fsync` is issued (it is a cache — partial writes after power
//!   loss are caught by the framing and payload checksums and recomputed).
//! * **Zero-allocation lookup**: unlike naive `HashMap<(owner, parent, Box<[u32]>), RecId>`,
//!   lookups probe a `PassThroughBuild` hash bucket on `block_hash(owner, parent, tokens)` and
//!   compare `&*rec.tokens == tokens` in place — zero heap allocations on admission and persist,
//!   and 100% exact even under `--features degenerate-hash`.
//! * **Identity & tenant safety across restarts**: blocks are scoped by full [`ModelIdentity`],
//!   [`DiskConfig::arithmetic`], [`KvStorage::bytes_format`] (including format and `Nhd`/`Hnd`
//!   order), endianness, full [`RequestIdentity`] (never process-local namespace numbers), all
//!   prefix tokens, and a 128-bit checksum bound to `(segment, ordinal)`.
//! * **Multi-process safe & private**: existing segments are never mutated, new files use
//!   mode `0600` (directories `0700`), corrupt segments are deleted automatically, and LRU
//!   eviction removes oldest segments across all identities in `dir`.
//! * **Parallel readback & weight digest**: [`PagedKvCache::create_sequence`] restores missing
//!   blocks across `DiskConfig::threads` threads directly into primary storage; [`file_digest`]
//!   hashes weight files in parallel at memory/SSD speed.

use std::collections::{HashMap, HashSet};
use std::fs::{self, File, OpenOptions};
use std::hash::{BuildHasher, Hasher};
use std::io::{self, Write};
use std::path::{Path, PathBuf};
use std::sync::mpsc::{self, Receiver, Sender};
use std::sync::Mutex;
use std::thread::JoinHandle;
use std::time::{Duration, Instant, SystemTime};

use crate::error::CacheError;
use crate::hash::{block_hash, finalize, token_hash, Checksum, PassThroughBuild};
use crate::identity::{ModelIdentity, PositionEncoding, RequestIdentity, REGISTRY_NAMESPACE_BASE};
use crate::manager::SeqId;
use crate::storage::{BlockSource, KvStorage, PagedKvCache};

const MAGIC: &[u8; 8] = b"KVXDISK2";
/// Chunk size streamed during checksum & readback so data stays hot in L2 cache.
const PIECE: usize = 128 << 10;
/// Minimum interval between updating an `.idx` file's mtime for cross-process LRU.
const MARK_EVERY: Duration = Duration::from_secs(60);

/// Settings of the segmented async disk tier.
#[derive(Debug, Clone)]
pub struct DiskConfig {
    /// Directory of the cache (created with mode `0700` on Unix if absent).
    pub dir: PathBuf,
    /// Everything about the engine and hardware that can change a bit of K/V and is not in
    /// [`ModelIdentity`] (e.g., `"candle-0.9-neon"`). Must not be empty.
    pub arithmetic: String,
    /// Byte limit for all segment files in `dir`, across all model identities.
    pub max_bytes: u64,
    /// Target size at which a new segment is opened (clamped to at most `max_bytes / 4`).
    pub segment_bytes: u64,
    /// Maximum bytes queued for the background writer thread.
    pub queue_bytes: usize,
    /// Number of threads reading blocks back in parallel on admission.
    pub threads: usize,
}

impl DiskConfig {
    /// Defaults: 4 GiB cap, 128 MiB segments, 32 MiB async write queue, 4 reader threads.
    pub fn new(dir: impl Into<PathBuf>, arithmetic: impl Into<String>) -> Self {
        DiskConfig {
            dir: dir.into(),
            arithmetic: arithmetic.into(),
            max_bytes: 4 << 30,
            segment_bytes: 128 << 20,
            queue_bytes: 32 << 20,
            threads: 4,
        }
    }
}

/// Counters and occupancy of the disk tier.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct DiskStats {
    /// Valid blocks loaded from existing segments when opened.
    pub loaded_blocks: u64,
    /// Blocks written by this process.
    pub stored_blocks: u64,
    /// Bytes of K/V written by this process.
    pub stored_bytes: u64,
    /// Blocks skipped during `persist` because the tier already held them.
    pub known_blocks: u64,
    /// Blocks read back into primary storage.
    pub restored_blocks: u64,
    /// Bytes of K/V read back into primary storage.
    pub restored_bytes: u64,
    /// Nanoseconds admissions spent reading back from disk.
    pub restore_ns: u64,
    /// Blocks rejected due to checksum mismatch or I/O error (triggers segment deletion).
    pub bad_blocks: u64,
    /// Segments deleted to stay under `max_bytes`.
    pub evicted_segments: u64,
    /// Failed write operations (after a write error this process stops writing).
    pub write_errors: u64,
    /// Number of blocks currently readable from disk.
    pub blocks: usize,
}

/// Result of [`PagedKvCache::persist`] / [`PagedKvCache::persist_all`].
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct HandedOver {
    /// Blocks copied into the async writer queue during this call.
    pub copied: usize,
    /// Remaining full computed blocks of the sequence not yet handed over.
    pub left: usize,
}

type RecId = u64;
const ROOT: RecId = 0;

#[derive(Debug)]
struct Rec {
    segment: u64,
    ordinal: u32,
    owner: u32,
    depth: u32,
    parent: RecId,
    /// Exact tokens of this block (enables zero-allocation bucket verification).
    tokens: Box<[u32]>,
    /// Hash of the owner and all tokens up to the end of this block.
    chain: u64,
    /// `None` while still queued in the background writer thread.
    sum: Option<[u64; 2]>,
    /// Content id last assigned to this block in primary storage.
    cid: Option<u64>,
}

#[derive(Debug)]
struct Segment {
    used: SystemTime,
    marked: SystemTime,
    waiting: usize,
}

#[derive(Debug)]
struct Current {
    id: u64,
    next: u32,
    owners: HashSet<u32>,
}

#[derive(Debug, Clone, Copy)]
struct Cursor {
    blocks: usize,
    rec: RecId,
}

#[derive(Debug)]
enum Job {
    Begin(PathBuf, Vec<u8>),
    Note(Vec<u8>),
    Block {
        rec: RecId,
        seed: u64,
        kv: Vec<u8>,
        head: Vec<u8>,
        tail: Vec<u8>,
    },
}

#[derive(Debug)]
struct Ack {
    rec: RecId,
    kv: Vec<u8>,
    sum: Result<[u64; 2], String>,
}

/// Append-only segmented asynchronous disk tier (see module docs).
#[derive(Debug)]
pub struct DiskTier {
    cfg: DiskConfig,
    home: PathBuf,
    identity_sum: [u64; 2],
    block_bytes: usize,
    block_size: usize,
    owners: HashMap<Vec<u8>, u32>,
    owner_names: Vec<Vec<u8>>,
    /// Zero-alloc prefix bucket map: `block_hash(owner as u64, parent, tokens) -> Vec<RecId>`.
    index: HashMap<u64, Vec<RecId>, PassThroughBuild>,
    recs: HashMap<RecId, Rec>,
    next_rec: RecId,
    segments: HashMap<u64, Segment>,
    current: Option<Current>,
    cursors: HashMap<u64, Cursor>,
    jobs: Option<Mutex<Sender<Job>>>,
    acks: Mutex<Receiver<Ack>>,
    writer: Option<JoinHandle<()>>,
    spare: Vec<Vec<u8>>,
    waiting: usize,
    stopped: Option<String>,
    stats: DiskStats,
}

/// Computes a fast 128-bit parallel file digest suitable for [`ModelIdentity::weights_revision`].
pub fn file_digest(path: &Path) -> io::Result<String> {
    const PART: u64 = 32 << 20;
    let file = File::open(path)?;
    let len = file.metadata()?.len();
    let next = std::sync::atomic::AtomicU64::new(0);
    let work = || -> io::Result<Vec<(u64, [u64; 2])>> {
        let (mut buf, mut sums) = (vec![0u8; PIECE], Vec::new());
        loop {
            let part = next.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            let (start, end) = (part * PART, ((part + 1) * PART).min(len));
            if start >= end {
                return Ok(sums);
            }
            let mut sum = Checksum::new(part);
            for at in (start..end).step_by(PIECE) {
                let piece = &mut buf[..PIECE.min((end - at) as usize)];
                read_exact_at(&file, piece, at)?;
                sum.update(piece);
            }
            sums.push((part, sum.finish()));
        }
    };
    let mut parts = std::thread::scope(|s| {
        let threads: Vec<_> = (0..4).map(|_| s.spawn(work)).collect();
        let mut all = Vec::new();
        for t in threads {
            all.extend(
                t.join()
                    .map_err(|_| io::Error::other("digest thread panicked"))??,
            );
        }
        io::Result::Ok(all)
    })?;
    parts.sort_unstable();
    let bytes: Vec<u8> = parts
        .iter()
        .flat_map(|(_, s)| s)
        .flat_map(|x| x.to_le_bytes())
        .collect();
    let [a, b] = sum_of(&bytes, len);
    Ok(format!("{a:016x}{b:016x}"))
}

// ---- encoding helpers -----------------------------------------------------------------

fn put(out: &mut Vec<u8>, field: &[u8]) {
    out.extend_from_slice(&(field.len() as u64).to_le_bytes());
    out.extend_from_slice(field);
}

fn identity_bytes(m: &ModelIdentity, arithmetic: &str, stored_as: &str, shape: [usize; 4]) -> Vec<u8> {
    let mut out = MAGIC.to_vec();
    // Include target endianness so cross-endian files never alias.
    out.push(u8::from(cfg!(target_endian = "big")));
    for x in shape {
        out.extend_from_slice(&(x as u64).to_le_bytes());
    }
    put(&mut out, stored_as.as_bytes());
    put(&mut out, arithmetic.as_bytes());
    let ModelIdentity {
        model,
        weights_revision,
        num_layers,
        num_query_heads,
        num_kv_heads,
        head_dim,
        kv_format,
        position,
        attention_window,
        tokenizer,
    } = m;
    for s in [model, weights_revision, kv_format, tokenizer] {
        put(&mut out, s.as_bytes());
    }
    for n in [num_layers, num_query_heads, num_kv_heads, head_dim] {
        out.extend_from_slice(&n.to_le_bytes());
    }
    put(&mut out, format!("{attention_window:?}").as_bytes());
    match position {
        PositionEncoding::Rope {
            theta_bits,
            scaling,
            rotary_dims,
        } => {
            out.push(1);
            out.extend_from_slice(&theta_bits.to_le_bytes());
            out.extend_from_slice(&rotary_dims.to_le_bytes());
            put(&mut out, scaling.as_deref().unwrap_or("").as_bytes());
            out.push(u8::from(scaling.is_some()));
        }
        PositionEncoding::None => out.push(0),
        PositionEncoding::Other(s) => {
            out.push(2);
            put(&mut out, s.as_bytes());
        }
    }
    out
}

fn owner_bytes(namespace: u64, req: Option<&RequestIdentity>) -> Vec<u8> {
    let mut out = Vec::new();
    match req {
        Some(RequestIdentity {
            tenant,
            adapter,
            salt,
        }) => {
            out.push(1);
            put(&mut out, tenant.as_bytes());
            out.push(u8::from(adapter.is_some()));
            if let Some(a) = adapter {
                put(&mut out, a.as_bytes());
            }
            put(&mut out, salt);
        }
        None => {
            out.push(0);
            out.extend_from_slice(&namespace.to_le_bytes());
        }
    }
    out
}

fn sum_of(bytes: &[u8], seed: u64) -> [u64; 2] {
    let mut c = Checksum::new(seed);
    c.update(bytes);
    c.finish()
}

fn seed_of(segment: u64, ordinal: u32) -> u64 {
    finalize(segment ^ (ordinal as u64).wrapping_mul(0x9e37_79b9_7f4a_7c15))
}

fn chain_of(parent: u64, owner: &[u8], tokens: &[u32]) -> u64 {
    finalize(parent ^ token_hash(tokens).rotate_left(17) ^ sum_of(owner, 1)[0])
}

/// `[length: u32][body][checksum: u64]`.
fn frame(body: &[u8]) -> Vec<u8> {
    let mut out = Vec::with_capacity(body.len() + 12);
    out.extend_from_slice(&(body.len() as u32).to_le_bytes());
    out.extend_from_slice(body);
    out.extend_from_slice(&sum_of(body, 2)[0].to_le_bytes());
    out
}

struct Fields<'a>(&'a [u8]);

impl<'a> Fields<'a> {
    fn take(&mut self, n: usize) -> Option<&'a [u8]> {
        let (a, b) = self.0.split_at_checked(n)?;
        self.0 = b;
        Some(a)
    }
    fn u32(&mut self) -> Option<u32> {
        Some(u32::from_le_bytes(self.take(4)?.try_into().ok()?))
    }
    fn u64(&mut self) -> Option<u64> {
        Some(u64::from_le_bytes(self.take(8)?.try_into().ok()?))
    }
    fn frame(&mut self) -> Option<Fields<'a>> {
        let n = self.u32()? as usize;
        let body = self.take(n)?;
        (self.u64()? == sum_of(body, 2)[0]).then_some(Fields(body))
    }
}

struct Found {
    segment: u64,
    ordinal: u32,
    owner: u32,
    depth: u32,
    parent: (u64, u32),
    chain: u64,
    sum: [u64; 2],
    tokens: Box<[u32]>,
}

#[cfg(unix)]
fn read_exact_at(f: &File, buf: &mut [u8], at: u64) -> io::Result<()> {
    std::os::unix::fs::FileExt::read_exact_at(f, buf, at)
}

#[cfg(windows)]
fn read_exact_at(f: &File, mut buf: &mut [u8], mut at: u64) -> io::Result<()> {
    while !buf.is_empty() {
        match std::os::windows::fs::FileExt::seek_read(f, buf, at)? {
            0 => return Err(io::ErrorKind::UnexpectedEof.into()),
            n => (buf, at) = (&mut buf[n..], at + n as u64),
        }
    }
    Ok(())
}

#[cfg(not(any(unix, windows)))]
fn read_exact_at(_: &File, _: &mut [u8], _: u64) -> io::Result<()> {
    Err(io::ErrorKind::Unsupported.into())
}

fn create_private(path: &Path) -> io::Result<File> {
    let mut o = OpenOptions::new();
    o.write(true).create_new(true);
    #[cfg(unix)]
    std::os::unix::fs::OpenOptionsExt::mode(&mut o, 0o600);
    o.open(path)
}

fn create_private_dir(path: &Path) -> io::Result<()> {
    let mut b = fs::DirBuilder::new();
    b.recursive(true);
    #[cfg(unix)]
    std::os::unix::fs::DirBuilderExt::mode(&mut b, 0o700);
    b.create(path)
}

fn random_id() -> u64 {
    let mut h = std::collections::hash_map::RandomState::new().build_hasher();
    h.write_u32(std::process::id());
    h.finish().max(1)
}

fn disk_error(what: &str, path: &Path, e: impl std::fmt::Display) -> CacheError {
    CacheError::Disk(format!("{what} {}: {e}", path.display()))
}

// ---- async writer thread --------------------------------------------------------------

fn write_jobs(jobs: Receiver<Job>, acks: Sender<Ack>) {
    let mut files: Result<(File, File), String> = Err("no segment".into());
    for job in jobs {
        match job {
            Job::Begin(base, first) => {
                files = create_private(&base.with_extension("kv"))
                    .and_then(|kv| Ok((kv, create_private(&base.with_extension("idx"))?)))
                    .and_then(|mut f| f.1.write_all(&first).map(|()| f))
                    .map_err(|e| format!("{}: {e}", base.display()));
            }
            Job::Note(record) => {
                if let Ok((_, idx)) = &mut files {
                    if let Err(e) = idx.write_all(&record) {
                        files = Err(e.to_string());
                    }
                }
            }
            Job::Block {
                rec,
                seed,
                kv,
                mut head,
                tail,
            } => {
                let sum = match &mut files {
                    Err(why) => Err(why.clone()),
                    Ok((data, idx)) => {
                        let sum = sum_of(&kv, seed);
                        head.extend(sum.iter().flat_map(|s| s.to_le_bytes()));
                        head.extend_from_slice(&tail);
                        // Write K/V payload BEFORE its index record so any readable record points to data.
                        let written = data.write_all(&kv).and_then(|()| idx.write_all(&frame(&head)));
                        written.map(|()| sum).map_err(|e| e.to_string())
                    }
                };
                if let Err(why) = &sum {
                    files = Err(why.clone());
                }
                if acks.send(Ack { rec, kv, sum }).is_err() {
                    return;
                }
            }
        }
    }
}

// ---- parallel verified readback source ------------------------------------------------

struct Plan {
    files: HashMap<u64, File>,
    blocks: Vec<(u64, u32, [u64; 2])>,
    block_bytes: usize,
}

impl BlockSource for Plan {
    fn read_block(&self, index: usize, put: &mut dyn FnMut(&[u8])) -> bool {
        let Some(&(segment, ordinal, want)) = self.blocks.get(index) else {
            return false;
        };
        let Some(file) = self.files.get(&segment) else {
            return false;
        };
        let base = ordinal as u64 * self.block_bytes as u64;
        let mut buf = vec![0u8; PIECE.min(self.block_bytes)];
        let mut csum = Checksum::new(seed_of(segment, ordinal));
        let mut off = 0usize;
        while off < self.block_bytes {
            let n = buf.len().min(self.block_bytes - off);
            if read_exact_at(file, &mut buf[..n], base + off as u64).is_err() {
                return false;
            }
            csum.update(&buf[..n]);
            put(&buf[..n]);
            off += n;
        }
        csum.finish() == want
    }
}

// ---- DiskTier implementation ----------------------------------------------------------

impl DiskTier {
    fn open(
        cfg: DiskConfig,
        identity: Vec<u8>,
        block_bytes: usize,
        block_size: usize,
    ) -> Result<Self, CacheError> {
        if block_bytes == 0 || cfg.max_bytes < (block_bytes as u64).saturating_mul(4) {
            return Err(CacheError::Disk(
                "DiskConfig::max_bytes must hold at least four blocks".into(),
            ));
        }
        create_private_dir(&cfg.dir).map_err(|e| disk_error("cannot create", &cfg.dir, e))?;
        let identity_sum = sum_of(&identity, 0);
        let dir_name = format!("{:016x}{:016x}", identity_sum[0], identity_sum[1]);
        let home = cfg.dir.join(dir_name);
        create_private_dir(&home).map_err(|e| disk_error("cannot create", &home, e))?;

        let id_path = home.join("identity");
        if id_path.exists() {
            let existing = fs::read(&id_path).map_err(|e| disk_error("cannot read", &id_path, e))?;
            if existing != identity {
                return Err(CacheError::Disk(
                    "disk tier identity collision or mismatch".into(),
                ));
            }
        } else {
            let tmp = home.join(format!("identity.{}.tmp", random_id()));
            if let Ok(mut f) = create_private(&tmp) {
                f.write_all(&identity)
                    .map_err(|e| disk_error("cannot write", &tmp, e))?;
                drop(f);
                let _ = fs::rename(&tmp, &id_path);
                let _ = fs::remove_file(&tmp);
            }
        }

        let (jobs, rx_jobs) = mpsc::channel();
        let (tx_acks, acks) = mpsc::channel();
        let writer = std::thread::Builder::new()
            .name("kvx-disk-writer".into())
            .spawn(move || write_jobs(rx_jobs, tx_acks))
            .map_err(|e| CacheError::Disk(format!("cannot spawn disk writer: {e}")))?;

        let mut t = DiskTier {
            cfg,
            home,
            identity_sum,
            block_bytes,
            block_size,
            owners: HashMap::new(),
            owner_names: Vec::new(),
            index: HashMap::default(),
            recs: HashMap::new(),
            next_rec: ROOT + 1,
            segments: HashMap::new(),
            current: None,
            cursors: HashMap::new(),
            jobs: Some(Mutex::new(jobs)),
            acks: Mutex::new(acks),
            writer: Some(writer),
            spare: Vec::new(),
            waiting: 0,
            stopped: None,
            stats: DiskStats::default(),
        };
        t.load()?;
        t.stats.loaded_blocks = t.recs.len() as u64;
        Ok(t)
    }

    /// Returns point-in-time counters and currently readable block count.
    pub fn stats(&self) -> DiskStats {
        DiskStats {
            blocks: self.recs.values().filter(|r| r.sum.is_some()).count(),
            ..self.stats
        }
    }

    /// Estimated bytes currently held on disk for this identity's readable blocks.
    pub fn bytes(&self) -> usize {
        self.recs.values().filter(|r| r.sum.is_some()).count() * self.block_bytes
    }

    /// Reason this process stopped writing after a write error, if any (reads keep working).
    pub fn stopped(&self) -> Option<&str> {
        self.stopped.as_deref()
    }

    /// Identity-scoped directory holding this cache's segments.
    pub fn home(&self) -> &Path {
        &self.home
    }

    fn owner(&mut self, bytes: Vec<u8>) -> u32 {
        if let Some(&id) = self.owners.get(&bytes) {
            return id;
        }
        let id = self.owner_names.len() as u32;
        self.owner_names.push(bytes.clone());
        self.owners.insert(bytes, id);
        id
    }

    #[inline]
    fn insert_index(&mut self, owner: u32, parent: RecId, tokens: &[u32], rec: RecId) {
        let h = block_hash(owner as u64, parent, tokens);
        self.index.entry(h).or_default().push(rec);
    }

    /// Zero-allocation exact lookup of child record matching `(owner, parent, tokens)`.
    #[inline]
    fn child(&self, owner: u32, parent: RecId, tokens: &[u32]) -> Option<RecId> {
        let h = block_hash(owner as u64, parent, tokens);
        let bucket = self.index.get(&h)?;
        for &id in bucket {
            if let Some(r) = self.recs.get(&id) {
                if r.owner == owner && r.parent == parent && &*r.tokens == tokens {
                    return Some(id);
                }
            }
        }
        None
    }

    fn load(&mut self) -> Result<(), CacheError> {
        let mut found = Vec::new();
        let list = fs::read_dir(&self.home).map_err(|e| disk_error("cannot read", &self.home, e))?;
        for path in list.filter_map(|e| Some(e.ok()?.path())) {
            let id = segment_id(&path, "idx");
            if let (Some(id), Ok(bytes), Ok(kv)) =
                (id, fs::read(&path), fs::metadata(path.with_extension("kv")))
            {
                let used = fs::metadata(&path)
                    .and_then(|m| m.modified())
                    .unwrap_or(SystemTime::UNIX_EPOCH);
                let whole = kv.len() / self.block_bytes as u64;
                if self.parse(id, &bytes, whole, &mut found).is_some() {
                    self.segments.insert(
                        id,
                        Segment {
                            used,
                            marked: used,
                            waiting: 0,
                        },
                    );
                }
            }
        }
        found.sort_by_key(|f| f.depth);
        let mut at: HashMap<(u64, u32), RecId> = HashMap::with_capacity(found.len());
        for f in found {
            let (parent, chain) = if f.depth == 0 {
                (ROOT, 0)
            } else {
                match at.get(&f.parent) {
                    Some(id) if self.recs[id].depth + 1 == f.depth => (*id, self.recs[id].chain),
                    _ => continue,
                }
            };
            if chain_of(chain, &self.owner_names[f.owner as usize], &f.tokens) != f.chain {
                continue;
            }
            if let Some(existing) = self.child(f.owner, parent, &f.tokens) {
                at.insert((f.segment, f.ordinal), existing);
                continue;
            }
            let id = self.next_rec;
            self.next_rec += 1;
            at.insert((f.segment, f.ordinal), id);
            self.insert_index(f.owner, parent, &f.tokens, id);
            self.recs.insert(
                id,
                Rec {
                    segment: f.segment,
                    ordinal: f.ordinal,
                    owner: f.owner,
                    depth: f.depth,
                    parent,
                    tokens: f.tokens,
                    chain: f.chain,
                    sum: Some(f.sum),
                    cid: None,
                },
            );
        }
        Ok(())
    }

    fn parse(&mut self, id: u64, bytes: &[u8], whole: u64, found: &mut Vec<Found>) -> Option<()> {
        let mut all = Fields(bytes);
        let mut first = all.frame()?;
        let fits = first.take(8)? == MAGIC
            && first.u64()? == id
            && [first.u64()?, first.u64()?] == self.identity_sum
            && first.u64()? == self.block_bytes as u64
            && first.u32()? as usize == self.block_size;
        if !fits {
            return None;
        }
        let mut owners = HashMap::new();
        while let Some(mut f) = all.frame() {
            let kind = f.take(1)?[0];
            if kind == b'o' {
                let n = f.u32()?;
                owners.insert(n, self.owner(f.0.to_vec()));
            } else if kind == b'b' {
                let (ordinal, owner, depth) = (f.u32()?, f.u32()?, f.u32()?);
                let parent = (f.u64()?, f.u32()?);
                let (chain, sum) = (f.u64()?, [f.u64()?, f.u64()?]);
                let tokens: Box<[u32]> =
                    f.0.as_chunks::<4>()
                        .0
                        .iter()
                        .map(|b| u32::from_le_bytes(*b))
                        .collect();
                if let (Some(&owner), true) = (
                    owners.get(&owner),
                    tokens.len() == self.block_size && (ordinal as u64) < whole,
                ) {
                    found.push(Found {
                        segment: id,
                        ordinal,
                        owner,
                        depth,
                        parent,
                        chain,
                        sum,
                        tokens,
                    });
                }
            }
        }
        Some(())
    }

    fn collect(&mut self, left: usize) {
        while self.waiting > 0 {
            let rx = self.acks.get_mut().unwrap_or_else(|e| e.into_inner());
            let ack = if self.waiting > left {
                rx.recv().ok()
            } else {
                rx.try_recv().ok()
            };
            let Some(Ack { rec, kv, sum }) = ack else {
                if self.waiting > left {
                    self.stop("the writing thread is gone".into());
                    self.waiting = 0;
                }
                return;
            };
            self.waiting -= 1;
            if self.spare.len() * self.block_bytes < self.cfg.queue_bytes / 4 {
                self.spare.push(kv);
            }
            let Some(r) = self.recs.get_mut(&rec) else {
                continue;
            };
            if let Some(s) = self.segments.get_mut(&r.segment) {
                s.waiting = s.waiting.saturating_sub(1);
            }
            match sum {
                Ok(sum) => {
                    r.sum = Some(sum);
                    self.stats.stored_blocks += 1;
                    self.stats.stored_bytes += self.block_bytes as u64;
                }
                Err(why) => {
                    self.forget(rec);
                    self.stats.write_errors += 1;
                    self.stop(why);
                }
            }
        }
    }

    fn stop(&mut self, why: String) {
        self.stopped.get_or_insert(why);
        self.current = None;
    }

    fn rebuild_index_prune(&mut self) {
        let recs = &self.recs;
        self.index.retain(|_, bucket| {
            bucket.retain(|id| recs.contains_key(id));
            !bucket.is_empty()
        });
    }

    fn forget(&mut self, rec: RecId) {
        self.recs.remove(&rec);
        self.forget_orphans();
    }

    fn forget_orphans(&mut self) {
        let mut order: Vec<_> = self.recs.iter().map(|(&id, r)| (r.depth, id)).collect();
        order.sort_unstable();
        for (_, id) in order {
            let parent = self.recs[&id].parent;
            if parent != ROOT && !self.recs.contains_key(&parent) {
                self.recs.remove(&id);
            }
        }
        self.rebuild_index_prune();
    }

    fn forget_segment(&mut self, id: u64) {
        if self.segments.remove(&id).is_some() {
            self.recs.retain(|_, r| r.segment != id);
            self.forget_orphans();
        }
        if self.current.as_ref().is_some_and(|c| c.id == id) {
            self.current = None;
        }
    }

    fn delete_segment(&mut self, id: u64) {
        for ext in ["idx", "kv"] {
            let _ = fs::remove_file(self.path(id, ext));
        }
        self.forget_segment(id);
    }

    fn find(&self, owner: u32, tokens: &[u32]) -> Vec<RecId> {
        let (mut at, mut out) = (ROOT, Vec::new());
        for block in tokens.chunks_exact(self.block_size) {
            match self.child(owner, at, block) {
                Some(id) if self.recs[&id].sum.is_some() => at = id,
                _ => break,
            }
            out.push(at);
        }
        out
    }

    fn mark_used(&mut self, recs: &[RecId]) {
        let now = SystemTime::now();
        let ids: HashSet<u64> = recs.iter().map(|id| self.recs[id].segment).collect();
        for id in ids {
            let path = self.path(id, "idx");
            if let Some(s) = self.segments.get_mut(&id) {
                s.used = now;
                if now.duration_since(s.marked).is_ok_and(|d| d > MARK_EVERY) {
                    s.marked = now;
                    let _ = OpenOptions::new()
                        .append(true)
                        .open(path)
                        .and_then(|f| f.set_modified(now));
                }
            }
        }
    }

    fn path(&self, id: u64, ext: &str) -> PathBuf {
        self.home.join(format!("{id:016x}.{ext}"))
    }

    fn make_room(&mut self) -> bool {
        let limit = self.cfg.max_bytes.saturating_sub(self.segment_bytes());
        let (mut all, mut total) = (Vec::new(), 0u64);
        let homes = fs::read_dir(&self.cfg.dir).into_iter().flatten().flatten();
        for home in homes.map(|e| e.path()).filter(|p| p.join("identity").is_file()) {
            for path in fs::read_dir(home)
                .into_iter()
                .flatten()
                .flatten()
                .map(|e| e.path())
            {
                let Some(id) = segment_id(&path, "kv") else {
                    continue;
                };
                let idx = path.with_extension("idx");
                let size = |p: &Path| fs::metadata(p).map_or(0, |m| m.len());
                let bytes = size(&path) + size(&idx);
                total += bytes;
                let mut used = fs::metadata(&idx)
                    .or_else(|_| fs::metadata(&path))
                    .and_then(|m| m.modified())
                    .unwrap_or(SystemTime::UNIX_EPOCH);
                if let Some(s) = self.segments.get(&id) {
                    if s.waiting > 0 {
                        continue;
                    }
                    used = used.max(s.used);
                }
                all.push((used, idx, bytes, id));
            }
        }
        all.sort();
        for (_, idx, bytes, id) in all {
            if total <= limit {
                break;
            }
            let gone =
                |p: &Path| fs::remove_file(p).map_or_else(|e| e.kind() == io::ErrorKind::NotFound, |()| true);
            if gone(&idx) && gone(&idx.with_extension("kv")) {
                total = total.saturating_sub(bytes);
                self.stats.evicted_segments += 1;
                self.forget_segment(id);
            }
        }
        total <= limit
    }

    fn segment_bytes(&self) -> u64 {
        self.cfg.segment_bytes.min(self.cfg.max_bytes / 4)
    }

    fn send(&mut self, job: Job) {
        let sent = self
            .jobs
            .as_mut()
            .is_some_and(|j| j.get_mut().unwrap_or_else(|e| e.into_inner()).send(job).is_ok());
        if !sent {
            self.stop("the writing thread is gone".into());
        }
    }

    fn begin_segment(&mut self) -> bool {
        let block = (self.block_bytes + 61 + 4 * self.block_size) as u64;
        let per_segment = (self.segment_bytes().saturating_sub(1024) / block).max(1);
        if self
            .current
            .as_ref()
            .is_some_and(|c| (c.next as u64) < per_segment)
        {
            return true;
        }
        self.current = None;
        if !self.make_room() {
            return false;
        }
        let id = loop {
            let candidate = random_id();
            if !self.segments.contains_key(&candidate) {
                break candidate;
            }
        };
        let mut head = Vec::with_capacity(8 + 8 + 16 + 8 + 4);
        head.extend_from_slice(MAGIC);
        head.extend_from_slice(&id.to_le_bytes());
        head.extend_from_slice(&self.identity_sum[0].to_le_bytes());
        head.extend_from_slice(&self.identity_sum[1].to_le_bytes());
        head.extend_from_slice(&(self.block_bytes as u64).to_le_bytes());
        head.extend_from_slice(&(self.block_size as u32).to_le_bytes());
        let base = self.home.join(format!("{id:016x}"));
        let now = SystemTime::now();
        self.segments.insert(
            id,
            Segment {
                used: now,
                marked: now,
                waiting: 0,
            },
        );
        self.current = Some(Current {
            id,
            next: 0,
            owners: HashSet::new(),
        });
        self.send(Job::Begin(base, frame(&head)));
        true
    }

    fn has_room(&self) -> bool {
        self.waiting == 0 || (self.waiting + 1) * self.block_bytes <= self.cfg.queue_bytes
    }

    fn store(&mut self, owner: u32, parent: RecId, tokens: &[u32], kv: Vec<u8>) -> Option<RecId> {
        if !self.begin_segment() {
            return None;
        }
        let need_owner = !self.current.as_ref()?.owners.contains(&owner);
        if need_owner {
            let mut body = Vec::with_capacity(5 + self.owner_names[owner as usize].len());
            body.push(b'o');
            body.extend_from_slice(&owner.to_le_bytes());
            body.extend_from_slice(&self.owner_names[owner as usize]);
            self.send(Job::Note(frame(&body)));
            self.current.as_mut()?.owners.insert(owner);
        }
        let (depth, parent_loc, parent_chain) = if parent == ROOT {
            (0u32, (0u64, 0u32), 0u64)
        } else {
            let p = self.recs.get(&parent)?;
            (p.depth + 1, (p.segment, p.ordinal), p.chain)
        };
        let chain = chain_of(parent_chain, &self.owner_names[owner as usize], tokens);
        let (segment, ordinal) = {
            let cur = self.current.as_mut()?;
            let ord = cur.next;
            cur.next += 1;
            (cur.id, ord)
        };
        let mut head = Vec::with_capacity(1 + 4 + 4 + 4 + 8 + 4 + 8 + 16 + tokens.len() * 4);
        head.push(b'b');
        head.extend_from_slice(&ordinal.to_le_bytes());
        head.extend_from_slice(&owner.to_le_bytes());
        head.extend_from_slice(&depth.to_le_bytes());
        head.extend_from_slice(&parent_loc.0.to_le_bytes());
        head.extend_from_slice(&parent_loc.1.to_le_bytes());
        head.extend_from_slice(&chain.to_le_bytes());
        let tail = tokens.iter().flat_map(|t| t.to_le_bytes()).collect();
        let rec = self.next_rec;
        self.next_rec += 1;
        self.waiting += 1;
        self.segments.get_mut(&segment)?.waiting += 1;
        self.send(Job::Block {
            rec,
            seed: seed_of(segment, ordinal),
            kv,
            head,
            tail,
        });
        let boxed: Box<[u32]> = tokens.into();
        self.insert_index(owner, parent, &boxed, rec);
        self.recs.insert(
            rec,
            Rec {
                segment,
                ordinal,
                owner,
                depth,
                parent,
                tokens: boxed,
                chain,
                sum: None,
                cid: None,
            },
        );
        Some(rec)
    }

    pub(crate) fn released(&mut self, seq: SeqId) {
        self.cursors.remove(&seq.raw());
    }

    /// Deletes all segments of this identity.
    pub(crate) fn clear(&mut self) {
        self.collect(0);
        self.current = None;
        for id in self.segments.keys().copied().collect::<Vec<_>>() {
            self.delete_segment(id);
        }
        self.recs.clear();
        self.index.clear();
        self.cursors.clear();
    }

    /// Verifies internal disk-tier invariants (for tests).
    pub fn check_invariants(&self) -> Result<(), String> {
        let indexed: usize = self.index.values().map(Vec::len).sum();
        if indexed != self.recs.len() {
            return Err(format!("{indexed} keys for {} records", self.recs.len()));
        }
        for (&id, r) in &self.recs {
            let depth = match self.recs.get(&r.parent) {
                Some(p) => p.depth + 1,
                None if r.parent == ROOT => 0,
                None => return Err(format!("record {id} has lost its parent")),
            };
            if r.depth != depth || !self.segments.contains_key(&r.segment) {
                return Err(format!("record {id} is inconsistent"));
            }
            if self.child(r.owner, r.parent, &r.tokens) != Some(id) {
                return Err(format!("record {id} not found via zero-alloc index"));
            }
        }
        let open = self.recs.values().filter(|r| r.sum.is_none()).count();
        if open > self.waiting {
            return Err(format!("{open} blocks wait, {} known to", self.waiting));
        }
        Ok(())
    }
}

impl Drop for DiskTier {
    fn drop(&mut self) {
        self.jobs = None;
        if let Some(w) = self.writer.take() {
            let _ = w.join();
        }
    }
}

fn segment_id(path: &Path, ext: &str) -> Option<u64> {
    let stem = path.file_stem()?.to_str()?;
    let ours = path.extension()?.to_str()? == ext && stem.len() == 16;
    ours.then(|| u64::from_str_radix(stem, 16).ok()).flatten()
}

impl<S: KvStorage> PagedKvCache<S> {
    /// Attaches the async segmented disk tier. Requires [`Self::set_identity`] and prefix caching.
    pub fn enable_disk_tier(&mut self, cfg: DiskConfig) -> Result<(), CacheError> {
        self.check_poison()?;
        let bad = |why: &str| Err(CacheError::Disk(why.into()));
        let Some(r) = self.identity() else {
            return bad("a disk tier needs the identity of the model (call set_identity first)");
        };
        if cfg.arithmetic.is_empty() {
            return bad("DiskConfig::arithmetic must name what else determines the bits of K/V");
        }
        let c = self.manager.config();
        if !c.enable_prefix_caching {
            return bad("a disk tier needs prefix caching");
        }
        let l = *self.storage.layout();
        let shape = [l.layers, l.width, l.block_size, self.storage.block_bytes()];
        let id = identity_bytes(r.model(), &cfg.arithmetic, self.storage.bytes_format(), shape);
        self.disk = None;
        self.disk = Some(DiskTier::open(cfg, id, shape[3], l.block_size)?);
        Ok(())
    }

    /// Returns the attached disk tier, if any.
    pub fn disk_tier(&self) -> Option<&DiskTier> {
        self.disk.as_ref()
    }

    fn disk_owner(&self, namespace: u64) -> Vec<u8> {
        let registry = self.identity().filter(|_| namespace >= REGISTRY_NAMESPACE_BASE);
        owner_bytes(namespace, registry.and_then(|r| r.request(namespace)))
    }

    /// Hands up to `at_most` full computed blocks of `seq` not yet on disk to the async writer
    /// thread (non-blocking up to `queue_bytes`). Ideal to call between decode steps.
    pub fn persist(&mut self, seq: SeqId, at_most: usize) -> Result<HandedOver, CacheError> {
        self.hand_over(seq, at_most, false)
    }

    /// Hands over every full computed block of `seq` not yet on disk, waiting on the queue when full.
    pub fn persist_all(&mut self, seq: SeqId) -> Result<HandedOver, CacheError> {
        self.hand_over(seq, usize::MAX, true)
    }

    fn hand_over(&mut self, seq: SeqId, at_most: usize, wait: bool) -> Result<HandedOver, CacheError> {
        self.check_poison()?;
        if self.disk.is_none() {
            return Ok(HandedOver::default());
        }
        let bs = self.manager.config().block_size as usize;
        let full = self.manager.computed(seq)? / bs;
        let ns = self.manager.namespace(seq)?;
        let owner_bytes = self.disk_owner(ns);
        let d = self.disk.as_mut().expect("checked");
        d.collect(usize::MAX);
        if d.stopped.is_some() {
            return Ok(HandedOver::default());
        }
        let owner = d.owner(owner_bytes);
        let root = Cursor { blocks: 0, rec: ROOT };
        let start = d.cursors.get(&seq.raw()).copied();
        let mut c = start
            .filter(|c| c.rec == ROOT || d.recs.contains_key(&c.rec))
            .unwrap_or(root);
        let tokens = self.manager.tokens(seq)?;
        let table = self.manager.block_table(seq)?;
        let mut copied = 0usize;
        while c.blocks < full && d.stopped.is_none() {
            let toks = &tokens[c.blocks * bs..(c.blocks + 1) * bs];
            let rec = match d.child(owner, c.rec, toks) {
                Some(rec) => {
                    d.stats.known_blocks += 1;
                    rec
                }
                None => {
                    if wait && !d.has_room() {
                        d.collect(d.waiting.saturating_sub(1));
                    }
                    if copied == at_most || !d.has_room() {
                        break;
                    }
                    copied += 1;
                    let mut kv = d.spare.pop().unwrap_or_default();
                    self.storage.block_to_bytes(table[c.blocks], &mut kv)?;
                    match d.store(owner, c.rec, toks, kv) {
                        Some(rec) => rec,
                        None => break,
                    }
                }
            };
            c = Cursor {
                blocks: c.blocks + 1,
                rec,
            };
        }
        d.cursors.insert(seq.raw(), c);
        let left = if d.stopped.is_some() { 0 } else { full - c.blocks };
        Ok(HandedOver { copied, left })
    }

    /// Waits until all blocks handed over to the async writer have been written to segment files.
    pub fn flush_disk(&mut self) {
        if let Some(d) = &mut self.disk {
            d.collect(0);
        }
    }

    /// After admission: restores consecutive full prompt blocks missing from primary & host
    /// tiers in parallel across `DiskConfig::threads`. Returns tokens restored.
    pub(crate) fn restore_from_disk(&mut self, seq: SeqId, namespace: u64) -> Result<usize, CacheError> {
        let bs = self.manager.config().block_size as usize;
        let (_, have) = self.manager.prefix_chain(seq)?;
        if self.disk.is_none() || self.manager.computed(seq)? != have * bs {
            return Ok(0);
        }
        let t0 = Instant::now();
        let name = self.disk_owner(namespace);
        let d = self.disk.as_mut().expect("checked");
        d.collect(usize::MAX);
        let owner = d.owner(name);
        let recs = d.find(owner, self.manager.tokens(seq)?);
        d.mark_used(&recs);
        if recs.len() <= have {
            return Ok(0);
        }
        let recs = &recs[have..];
        let mut plan = Plan {
            files: HashMap::new(),
            blocks: Vec::with_capacity(recs.len()),
            block_bytes: d.block_bytes,
        };
        for id in recs {
            let r = &d.recs[id];
            if let std::collections::hash_map::Entry::Vacant(e) = plan.files.entry(r.segment) {
                if let Ok(f) = File::open(d.home.join(format!("{:016x}.kv", r.segment))) {
                    e.insert(f);
                }
            }
            plan.blocks.push((r.segment, r.ordinal, r.sum.expect("found")));
        }
        let table = self.manager.block_table(seq)?;
        let to = table[have..have + recs.len()].to_vec();
        let threads = d.cfg.threads;
        let read = self.storage_mut().blocks_from_bytes(&to, &plan, threads);
        let good = self.storage_result(read)?;
        let d = self.disk.as_mut().expect("checked");
        if let Some(&bad) = recs.get(good) {
            d.stats.bad_blocks += 1;
            let segment = d.recs[&bad].segment;
            if plan.files.contains_key(&segment) {
                d.delete_segment(segment);
            } else {
                d.forget_segment(segment);
            }
        }
        let cids: Vec<u64> = recs[..good]
            .iter()
            .map(|id| {
                let known = d.recs.get(id).and_then(|r| r.cid);
                known.unwrap_or_else(|| self.manager.issue_cid())
            })
            .collect();
        for (id, cid) in recs.iter().zip(&cids) {
            if let Some(r) = d.recs.get_mut(id) {
                r.cid = Some(*cid);
            }
        }
        d.stats.restored_blocks += good as u64;
        d.stats.restored_bytes += (good * d.block_bytes) as u64;
        self.manager.publish_restored(seq, &cids)?;
        d.stats.restore_ns += t0.elapsed().as_nanos() as u64;
        Ok(good * bs)
    }
}
