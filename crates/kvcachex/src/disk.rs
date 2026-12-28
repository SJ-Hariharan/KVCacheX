//! Disk tier: prefix blocks that survive a restart.
//!
//! With a tier ([`PagedKvCache::enable_disk_tier`]), the engine calls [`PagedKvCache::persist`] for sequences whose
//! prompt it wants to find again. Their full computed blocks go to files, each block once, however many
//! prompts begin with it. On admission, prompt blocks that neither the primary storage nor the host tier has are read
//! back, in this process or in a later one, and count as cached in the returned [`Admission`](crate::Admission).
//!
//! # When a block is used again
//!
//! A restored block must hold the bits that this engine would compute now. So a block is used only if all of this is equal:
//!
//! * **What computed it.** The tier needs a [`ModelIdentity`] and
//!   [`DiskConfig::arithmetic`], which names everything else that changes a bit of K/V: the version of the kernels, tables
//!   made with the system's `sin` and `cos`, the kind of CPU. Both are stored in full and compared in full.
//! * **Who may see it.** The whole [`RequestIdentity`] is stored, not the number that it got
//!   in one process. A raw namespace is stored as its number, so persist only sequences of namespaces that mean the same
//!   in every process.
//! * **The whole prefix.** A record names its parent record, and tokens are compared, not only hashes.
//! * **The bytes.** Every record has a checksum of its K/V that also covers the place of the block in its file. It finds
//!   accidents: torn writes, bad sectors, files cut off by a full disk. It does not protect against somebody who can write
//!   to the directory. A block that does not match is forgotten and computed again.
//!
//! # Files
//!
//! `DIR/<identity hash>/identity` and, per segment, `<id>.kv` (the stored bytes of one block after another) and `<id>.idx`
//! (one checksummed record per block, written after its K/V). Opening reads the `.idx` files only. Nothing is ever changed in
//! place, and a process writes to segments of its own only, so several processes can use one directory without a lock; each
//! sees what was there when it opened the directory. At the end of an `.idx` file a record that was not finished is ignored.
//!
//! Nothing is flushed to the device: what was written survives the end of the process, however it ends, and after a power
//! failure the checksums tell which blocks arrived. The files hold the token ids of the prompts and are readable by their
//! owner only.
//!
//! # Cost for the engine
//!
//! `persist` copies blocks into a bounded queue; a thread writes them. If the queue is full, the rest is left for the
//! next call. Restoring reads with several threads and returns when the K/V is in place. When the directory is over
//! [`DiskConfig::max_bytes`], whole segments go, the one that was not used for the longest time first.

use std::collections::{HashMap, HashSet};
use std::fs::{self, File, OpenOptions};
use std::hash::{BuildHasher, Hasher};
use std::io::{self, Write};
use std::path::{Path, PathBuf};
use std::sync::mpsc::{self, Receiver, Sender};
use std::thread::JoinHandle;
use std::time::{Duration, Instant, SystemTime};

use crate::error::CacheError;
use crate::hash::{finalize, token_hash, Checksum};
use crate::identity::{ModelIdentity, PositionEncoding, RequestIdentity, REGISTRY_NAMESPACE_BASE};
use crate::manager::SeqId;
use crate::storage::{BlockSource, KvStorage, PagedKvCache};

const MAGIC: &[u8; 8] = b"KVXDISK1";
/// Bytes that are read, checked and stored at a time, so that they stay in the cache of the core.
const PIECE: usize = 128 << 10;
/// A segment that is used is marked in the file system at most this often.
const MARK_EVERY: Duration = Duration::from_secs(60);

/// Settings of a disk tier.
#[derive(Debug, Clone)]
pub struct DiskConfig {
    /// Directory of the cache. It is created if it is not there. Use a local disk.
    pub dir: PathBuf,
    /// Everything about the engine and the machine that can change a bit of K/V and is not in the
    /// [`ModelIdentity`]. Must not be empty.
    pub arithmetic: String,
    /// Limit for all files in `dir`, those of other identities included.
    pub max_bytes: u64,
    /// Size at which a new segment is begun, and so the amount that is deleted at once. At most a quarter of `max_bytes`.
    pub segment_bytes: u64,
    /// Limit for copies of blocks that wait for the writing thread.
    pub queue_bytes: usize,
    /// Threads that read blocks back.
    pub threads: usize,
}

impl DiskConfig {
    /// 4 GiB in segments of 128 MiB, a queue of 32 MiB and 4 reading threads.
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

/// Counters of the disk tier.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct DiskStats {
    /// Blocks found in the directory when it was opened.
    pub loaded_blocks: u64,
    /// Blocks written by this process.
    pub stored_blocks: u64,
    /// Bytes of K/V written by this process.
    pub stored_bytes: u64,
    /// Blocks that need not be written because the tier had them.
    pub known_blocks: u64,
    /// Blocks read back into primary storage.
    pub restored_blocks: u64,
    /// Bytes of K/V read back.
    pub restored_bytes: u64,
    /// Nanoseconds admissions waited for reading.
    pub restore_ns: u64,
    /// Blocks that did not match their checksum or could not be read.
    pub bad_blocks: u64,
    /// Segments deleted to stay under the limit.
    pub evicted_segments: u64,
    /// Failed writes. After one, this process writes nothing more.
    pub write_errors: u64,
    /// Blocks that can be restored now.
    pub blocks: usize,
}

/// What [`PagedKvCache::persist`] did.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct HandedOver {
    /// Blocks copied for the writing thread.
    pub copied: usize,
    /// Full blocks of the sequence that are still to be handed over.
    pub left: usize,
}

type RecId = u64;
const ROOT: RecId = 0;

#[derive(Debug, PartialEq, Eq, Hash)]
struct Key {
    owner: u32,
    parent: RecId,
    tokens: Box<[u32]>,
}

#[derive(Debug)]
struct Rec {
    segment: u64,
    ordinal: u32,
    depth: u32,
    parent: RecId,
    /// Hash of the owner and of all tokens up to the end of this block.
    chain: u64,
    /// `None` until the block is in its file.
    sum: Option<[u64; 2]>,
    /// The content id with which the block was last in primary storage.
    cid: Option<u64>,
}

#[derive(Debug)]
struct Segment {
    used: SystemTime,
    marked: SystemTime,
    waiting: usize,
}

/// The segment that this process writes to.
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
    /// Begin a segment: its files without extension, and the first record.
    Begin(PathBuf, Vec<u8>),
    /// A record without K/V.
    Note(Vec<u8>),
    Block {
        rec: RecId,
        seed: u64,
        kv: Vec<u8>,
        /// The record up to the checksum of the K/V, and what comes after it.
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

/// Blocks on disk (see the module documentation).
#[derive(Debug)]
pub struct DiskTier {
    cfg: DiskConfig,
    home: PathBuf,
    identity_sum: [u64; 2],
    block_bytes: usize,
    block_size: usize,
    owners: HashMap<Vec<u8>, u32>,
    index: HashMap<Key, RecId>,
    recs: HashMap<RecId, Rec>,
    next_rec: RecId,
    segments: HashMap<u64, Segment>,
    current: Option<Current>,
    cursors: HashMap<u64, Cursor>,
    jobs: Option<Sender<Job>>,
    acks: Receiver<Ack>,
    writer: Option<JoinHandle<()>>,
    spare: Vec<Vec<u8>>,
    waiting: usize,
    stopped: Option<String>,
    stats: DiskStats,
}

/// 128 bits that change when the content of the file changes by accident, for
/// [`ModelIdentity::weights_revision`](crate::identity::ModelIdentity::weights_revision). Several threads read, so it takes about as
/// long as a copy. Somebody who wants two files to have the same digest can make them.
pub fn file_digest(path: &Path) -> io::Result<String> {
    const PART: u64 = 32 << 20;
    let file = File::open(path)?;
    let len = file.metadata()?.len();
    let next = std::sync::atomic::AtomicU64::new(0);
    let work = || -> io::Result<Vec<(u64, [u64; 2])>> {
        let (mut buf, mut sums) = (vec![0; PIECE], Vec::new());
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
                    .map_err(|_| io::Error::other("a reading thread panicked"))??,
            );
        }
        io::Result::Ok(all)
    })?;
    parts.sort_unstable();
    let bytes: Vec<u8> = (parts.iter().flat_map(|(_, s)| s).flat_map(|x| x.to_le_bytes())).collect();
    let [a, b] = sum_of(&bytes, len);
    Ok(format!("{a:016x}{b:016x}"))
}

// ---- bytes ------------------------------------------------------------------------------------------------------------

fn put(out: &mut Vec<u8>, field: &[u8]) {
    out.extend_from_slice(&(field.len() as u64).to_le_bytes());
    out.extend_from_slice(field);
}

/// Everything that must be equal for K/V to be used again, except the request's part.
fn identity_bytes(m: &ModelIdentity, arithmetic: &str, stored_as: &str, shape: [usize; 4]) -> Vec<u8> {
    let mut out = MAGIC.to_vec();
    for x in shape {
        out.extend_from_slice(&(x as u64).to_le_bytes());
    }
    put(&mut out, stored_as.as_bytes());
    put(&mut out, arithmetic.as_bytes());
    // Destructured, so that a new field cannot be forgotten here.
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
            out.push(scaling.is_some() as u8);
            put(&mut out, scaling.as_deref().unwrap_or("").as_bytes());
        }
        PositionEncoding::None => out.push(2),
        PositionEncoding::Other(s) => {
            out.push(3);
            put(&mut out, s.as_bytes());
        }
    }
    out
}

fn owner_bytes(namespace: u64, request: Option<&RequestIdentity>) -> Vec<u8> {
    let mut out = Vec::new();
    match request {
        None => {
            out.push(0);
            out.extend_from_slice(&namespace.to_le_bytes());
        }
        Some(RequestIdentity {
            tenant,
            adapter,
            salt,
        }) => {
            out.push(1);
            put(&mut out, tenant.as_bytes());
            out.push(adapter.is_some() as u8);
            put(&mut out, adapter.as_deref().unwrap_or("").as_bytes());
            put(&mut out, salt);
        }
    }
    out
}

fn sum_of(bytes: &[u8], seed: u64) -> [u64; 2] {
    let mut c = Checksum::new(seed);
    c.update(bytes);
    c.finish()
}

/// The checksum of a block's K/V also says where the block belongs.
fn seed_of(segment: u64, ordinal: u32) -> u64 {
    finalize(segment ^ finalize(ordinal as u64 + 1))
}

fn chain_of(parent: u64, owner: &[u8], tokens: &[u32]) -> u64 {
    finalize(parent ^ token_hash(tokens).rotate_left(17) ^ sum_of(owner, 1)[0])
}

/// `[length][body][checksum]`, with a body that begins with its kind.
fn frame(body: &[u8]) -> Vec<u8> {
    let mut out = Vec::with_capacity(body.len() + 12);
    out.extend_from_slice(&(body.len() as u32).to_le_bytes());
    out.extend_from_slice(body);
    out.extend_from_slice(&sum_of(body, 2)[0].to_le_bytes());
    out
}

/// Reads fields from a record. All of them are `None` once the bytes are used up.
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
    /// The body of the next frame, if it is whole.
    fn frame(&mut self) -> Option<Fields<'a>> {
        let n = self.u32()? as usize;
        let body = self.take(n)?;
        (self.u64()? == sum_of(body, 2)[0]).then_some(Fields(body))
    }
}

/// A block's record as it is in the file.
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

/// A new file for its owner only.
fn create(path: &Path) -> io::Result<File> {
    let mut o = OpenOptions::new();
    o.write(true).create_new(true);
    #[cfg(unix)]
    std::os::unix::fs::OpenOptionsExt::mode(&mut o, 0o600);
    o.open(path)
}

fn create_dir(path: &Path) -> io::Result<()> {
    let mut b = fs::DirBuilder::new();
    b.recursive(true);
    #[cfg(unix)]
    std::os::unix::fs::DirBuilderExt::mode(&mut b, 0o700);
    b.create(path)
}

/// A number that no other segment has: from the system's random source, through the standard library's hash maps.
fn random_id() -> u64 {
    let mut h = std::collections::hash_map::RandomState::new().build_hasher();
    h.write_u32(std::process::id());
    h.finish().max(1)
}

fn disk_error(what: &str, path: &Path, e: impl std::fmt::Display) -> CacheError {
    CacheError::Disk(format!("{what} {}: {e}", path.display()))
}

// ---- the writing thread -----------------------------------------------------------------------------------------------

fn write_jobs(jobs: Receiver<Job>, acks: Sender<Ack>) {
    let mut files: Result<(File, File), String> = Err("no segment".into());
    for job in jobs {
        match job {
            Job::Begin(base, first) => {
                files = create(&base.with_extension("kv"))
                    .and_then(|kv| Ok((kv, create(&base.with_extension("idx"))?)))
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
                        // The K/V first: a record promises that it is there.
                        let written = data.write_all(&kv).and_then(|()| idx.write_all(&frame(&head)));
                        written.map(|()| sum).map_err(|e| e.to_string())
                    }
                };
                if let Err(why) = &sum {
                    // What follows would be at the wrong place.
                    files = Err(why.clone());
                }
                if acks.send(Ack { rec, kv, sum }).is_err() {
                    return;
                }
            }
        }
    }
}

// ---- the tier ---------------------------------------------------------------------------------------------------------

/// Blocks to read, for the storage.
struct Plan {
    files: HashMap<u64, File>,
    blocks: Vec<(u64, u32, [u64; 2])>,
    block_bytes: usize,
}

impl BlockSource for Plan {
    fn read_block(&self, i: usize, store: &mut dyn FnMut(&[u8])) -> bool {
        thread_local!(static BUF: std::cell::RefCell<Vec<u8>> = const { std::cell::RefCell::new(Vec::new()) });
        let (segment, ordinal, want) = self.blocks[i];
        let Some(f) = self.files.get(&segment) else {
            return false;
        };
        let mut sum = Checksum::new(seed_of(segment, ordinal));
        BUF.with_borrow_mut(|buf| {
            buf.resize(PIECE, 0);
            let start = ordinal as u64 * self.block_bytes as u64;
            for at in (0..self.block_bytes).step_by(PIECE) {
                let piece = &mut buf[..PIECE.min(self.block_bytes - at)];
                if read_exact_at(f, piece, start + at as u64).is_err() {
                    return false;
                }
                sum.update(piece);
                store(piece);
            }
            sum.finish() == want
        })
    }
}

impl DiskTier {
    fn open(
        cfg: DiskConfig,
        identity: Vec<u8>,
        block_bytes: usize,
        block_size: usize,
    ) -> Result<Self, CacheError> {
        let identity_sum = sum_of(&identity, 3);
        let home = cfg.dir.join(format!("{:016x}", identity_sum[0]));
        create_dir(&home).map_err(|e| disk_error("cannot create", &home, e))?;
        let file = home.join("identity");
        match fs::read(&file) {
            Ok(there) if there == identity => {}
            Ok(_) => {
                return Err(disk_error(
                    "another identity is in",
                    &file,
                    "remove the directory",
                ))
            }
            Err(e) if e.kind() == io::ErrorKind::NotFound => {
                // Under another name first, so that nobody reads half of it.
                let new = home.join(format!("identity.{:016x}", random_id()));
                let made = create(&new).and_then(|mut f| f.write_all(&identity));
                made.and_then(|()| fs::rename(&new, &file))
                    .map_err(|e| disk_error("cannot write", &file, e))?;
            }
            Err(e) => return Err(disk_error("cannot read", &file, e)),
        }
        let (jobs, todo) = mpsc::channel();
        let (done, acks) = mpsc::channel();
        let writer = std::thread::Builder::new()
            .name("kvx-disk".into())
            .spawn(move || write_jobs(todo, done))
            .map_err(|e| disk_error("no thread for", &home, e))?;
        let mut t = DiskTier {
            cfg,
            home,
            identity_sum,
            block_bytes,
            block_size,
            owners: HashMap::new(),
            index: HashMap::new(),
            recs: HashMap::new(),
            next_rec: ROOT + 1,
            segments: HashMap::new(),
            current: None,
            cursors: HashMap::new(),
            jobs: Some(jobs),
            acks,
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

    /// Counters, and how many blocks can be restored now.
    pub fn stats(&self) -> DiskStats {
        DiskStats {
            blocks: self.recs.values().filter(|r| r.sum.is_some()).count(),
            ..self.stats
        }
    }

    /// Why this process does not write any more, if so. Reading goes on.
    pub fn stopped(&self) -> Option<&str> {
        self.stopped.as_deref()
    }

    /// The directory of this identity.
    pub fn home(&self) -> &Path {
        &self.home
    }

    fn owner(&mut self, bytes: Vec<u8>) -> u32 {
        let n = self.owners.len() as u32;
        *self.owners.entry(bytes).or_insert(n)
    }

    /// Reads the records of all segments. What cannot be understood is left alone and not used.
    fn load(&mut self) -> Result<(), CacheError> {
        let mut found = Vec::new();
        let list = fs::read_dir(&self.home).map_err(|e| disk_error("cannot read", &self.home, e))?;
        for path in list.filter_map(|e| Some(e.ok()?.path())) {
            let id = segment_id(&path, "idx");
            // A segment that another process deletes just now is no error.
            if let (Some(id), Ok(bytes), Ok(kv)) =
                (id, fs::read(&path), fs::metadata(path.with_extension("kv")))
            {
                let used = fs::metadata(&path)
                    .and_then(|m| m.modified())
                    .unwrap_or(SystemTime::UNIX_EPOCH);
                let whole = kv.len() / self.block_bytes as u64;
                if self.parse(id, &bytes, whole, &mut found).is_some() {
                    let s = Segment {
                        used,
                        marked: used,
                        waiting: 0,
                    };
                    self.segments.insert(id, s);
                }
            }
        }
        // Parents first. A record whose parent is gone can never be found, so it is left out.
        found.sort_by_key(|f| f.depth);
        let mut at: HashMap<(u64, u32), RecId> = HashMap::with_capacity(found.len());
        let names: HashMap<u32, Vec<u8>> = self.owners.iter().map(|(b, &n)| (n, b.clone())).collect();
        for f in found {
            let (parent, chain) = if f.depth == 0 {
                (ROOT, 0)
            } else {
                match at.get(&f.parent) {
                    Some(id) if self.recs[id].depth + 1 == f.depth => (*id, self.recs[id].chain),
                    _ => continue,
                }
            };
            if chain_of(chain, &names[&f.owner], &f.tokens) != f.chain {
                continue;
            }
            let key = Key {
                owner: f.owner,
                parent,
                tokens: f.tokens,
            };
            // Two processes can have written the same block. One is enough, and it is the parent of both's children.
            let next = self.next_rec;
            let id = *self.index.entry(key).or_insert(next);
            at.insert((f.segment, f.ordinal), id);
            if id == next {
                self.next_rec += 1;
                let rec = Rec {
                    segment: f.segment,
                    ordinal: f.ordinal,
                    depth: f.depth,
                    parent,
                    chain: f.chain,
                    sum: Some(f.sum),
                    cid: None,
                };
                self.recs.insert(id, rec);
            }
        }
        Ok(())
    }

    /// Takes the records out of an `.idx` file up to the first that is not whole. `None` if it is no segment of this identity.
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
                let tokens: Box<[u32]> = (f.0.as_chunks::<4>().0.iter())
                    .map(|b| u32::from_le_bytes(*b))
                    .collect();
                let owner = owners.get(&owner);
                if let (Some(&owner), true) =
                    (owner, tokens.len() == self.block_size && (ordinal as u64) < whole)
                {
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

    /// Takes in what the writer has done, and waits until at most `left` blocks are not written yet.
    fn collect(&mut self, left: usize) {
        while self.waiting > 0 {
            let ack = match self.waiting > left {
                true => self.acks.recv().ok(),
                false => self.acks.try_recv().ok(),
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
                s.waiting -= 1;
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

    fn forget(&mut self, rec: RecId) {
        self.recs.remove(&rec);
        self.index.retain(|_, id| *id != rec);
        self.forget_orphans();
    }

    /// Removes records that cannot be reached because one before them is gone.
    fn forget_orphans(&mut self) {
        let mut order: Vec<_> = self.recs.iter().map(|(&id, r)| (r.depth, id)).collect();
        order.sort_unstable();
        for (_, id) in order {
            let parent = self.recs[&id].parent;
            if parent != ROOT && !self.recs.contains_key(&parent) {
                self.recs.remove(&id);
            }
        }
        let recs = &self.recs;
        self.index.retain(|_, id| recs.contains_key(id));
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

    fn child(&self, owner: u32, parent: RecId, tokens: &[u32]) -> Option<RecId> {
        let tokens = tokens.into();
        self.index
            .get(&Key {
                owner,
                parent,
                tokens,
            })
            .copied()
    }

    /// The records of the first full blocks of `tokens` that can be read, as far as there is no gap.
    fn find(&mut self, owner: u32, tokens: &[u32]) -> Vec<RecId> {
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

    /// Notes that segments are in use, for [`Self::make_room`] here and in other processes.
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

    /// Deletes the segments that were not used for the longest time until another one fits. `false` if it never does.
    fn make_room(&mut self) -> bool {
        let limit = self.cfg.max_bytes.saturating_sub(self.segment_bytes());
        // (last use, newest first among equals, path of the .idx file, bytes)
        let (mut all, mut total) = (Vec::new(), 0);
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
            // First the records: K/V without them is only garbage.
            let gone =
                |p: &Path| fs::remove_file(p).map_or_else(|e| e.kind() == io::ErrorKind::NotFound, |()| true);
            if gone(&idx) && gone(&idx.with_extension("kv")) {
                total -= bytes;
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
        let sent = self.jobs.as_ref().is_some_and(|j| j.send(job).is_ok());
        if !sent {
            self.stop("the writing thread is gone".into());
        }
    }

    /// The segment for the next block.
    fn begin_segment(&mut self) -> bool {
        // A record is 61 bytes and the tokens; 1 KiB is for the first record and the owners.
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
            self.stop(format!("no room for a segment in {} bytes", self.cfg.max_bytes));
            return false;
        }
        let id = random_id();
        let mut first = MAGIC.to_vec();
        for x in [
            id,
            self.identity_sum[0],
            self.identity_sum[1],
            self.block_bytes as u64,
        ] {
            first.extend_from_slice(&x.to_le_bytes());
        }
        first.extend_from_slice(&(self.block_size as u32).to_le_bytes());
        self.send(Job::Begin(self.home.join(format!("{id:016x}")), frame(&first)));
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
        self.stopped.is_none()
    }

    /// Room for another block in the queue.
    fn has_room(&self) -> bool {
        self.waiting == 0 || (self.waiting + 1) * self.block_bytes <= self.cfg.queue_bytes
    }

    /// Hands a block to the writer.
    fn store(&mut self, owner: u32, parent: RecId, tokens: &[u32], kv: Vec<u8>) -> Option<RecId> {
        if !self.begin_segment() {
            return None;
        }
        let name = (self.owners.iter())
            .find(|(_, n)| **n == owner)
            .map(|(b, _)| b.clone())?;
        // Making room may have deleted it.
        let (depth, chain, above) = match self.recs.get(&parent) {
            Some(p) => (p.depth + 1, p.chain, (p.segment, p.ordinal)),
            None if parent == ROOT => (0, 0, (0, 0)),
            None => return None,
        };
        let c = self.current.as_mut()?;
        let (segment, ordinal) = (c.id, c.next);
        c.next += 1;
        if c.owners.insert(owner) {
            let mut note = vec![b'o'];
            note.extend_from_slice(&owner.to_le_bytes());
            note.extend_from_slice(&name);
            self.send(Job::Note(frame(&note)));
        }
        let chain = chain_of(chain, &name, tokens);
        let mut head = vec![b'b'];
        for x in [ordinal, owner, depth] {
            head.extend_from_slice(&x.to_le_bytes());
        }
        head.extend_from_slice(&above.0.to_le_bytes());
        head.extend_from_slice(&above.1.to_le_bytes());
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
        let key = Key {
            owner,
            parent,
            tokens: tokens.into(),
        };
        self.index.insert(key, rec);
        self.recs.insert(
            rec,
            Rec {
                segment,
                ordinal,
                depth,
                parent,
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

    /// Checks the tier's own records (tests).
    pub fn check_invariants(&self) -> Result<(), String> {
        if self.index.len() != self.recs.len() {
            return Err(format!(
                "{} keys for {} records",
                self.index.len(),
                self.recs.len()
            ));
        }
        for (k, id) in &self.index {
            let r = self.recs.get(id).ok_or("a key without a record")?;
            let depth = match self.recs.get(&k.parent) {
                Some(p) => p.depth + 1,
                None if k.parent == ROOT => 0,
                None => return Err(format!("record {id} has lost its parent")),
            };
            if r.parent != k.parent || r.depth != depth || !self.segments.contains_key(&r.segment) {
                return Err(format!("record {id} is inconsistent"));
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
    /// Waits until everything that was handed over is written.
    fn drop(&mut self) {
        self.jobs = None;
        if let Some(w) = self.writer.take() {
            let _ = w.join();
        }
    }
}

/// The id in `<16 hex digits>.<ext>`. Other files in the directory are not touched.
fn segment_id(path: &Path, ext: &str) -> Option<u64> {
    let stem = path.file_stem()?.to_str()?;
    let ours = path.extension()?.to_str()? == ext && stem.len() == 16;
    ours.then(|| u64::from_str_radix(stem, 16).ok()).flatten()
}

impl<S: KvStorage> PagedKvCache<S> {
    /// Attaches a disk tier. Needs an identity ([`Self::set_identity`]) and prefix caching.
    pub fn enable_disk_tier(&mut self, cfg: DiskConfig) -> Result<(), CacheError> {
        let bad = |why: &str| Err(CacheError::Disk(why.into()));
        let Some(r) = self.identity() else {
            return bad("a disk tier needs the identity of the model");
        };
        if cfg.arithmetic.is_empty() {
            return bad("DiskConfig::arithmetic must say what else determines the bits of K/V");
        }
        let c = self.manager.config();
        if !c.enable_prefix_caching {
            return bad("a disk tier needs prefix caching");
        }
        let l = *self.storage.layout();
        let shape = [l.layers, l.width, l.block_size, self.storage.block_bytes()];
        let id = identity_bytes(r.model(), &cfg.arithmetic, self.storage.bytes_format(), shape);
        // An old tier finishes its files first.
        self.disk = None;
        self.disk = Some(DiskTier::open(cfg, id, shape[3], l.block_size)?);
        Ok(())
    }

    /// The disk tier, if there is one.
    pub fn disk_tier(&self) -> Option<&DiskTier> {
        self.disk.as_ref()
    }

    fn disk_owner(&self, namespace: u64) -> Vec<u8> {
        let registry = self.identity().filter(|_| namespace >= REGISTRY_NAMESPACE_BASE);
        owner_bytes(namespace, registry.and_then(|r| r.request(namespace)))
    }

    /// Hands up to `at_most` full computed blocks of `seq` that are not on disk to the writing thread, as far as its queue has
    /// room. Made to be called between two decode steps: it only copies.
    ///
    /// Does nothing without a disk tier, or after a write failed ([`DiskTier::stopped`]).
    pub fn persist(&mut self, seq: SeqId, at_most: usize) -> Result<HandedOver, CacheError> {
        self.hand_over(seq, at_most, false)
    }

    /// [`Self::persist`] for all blocks. It waits for room in the queue, but not until the last blocks are written.
    pub fn persist_all(&mut self, seq: SeqId) -> Result<(), CacheError> {
        self.hand_over(seq, usize::MAX, true).map(|_| ())
    }

    fn hand_over(&mut self, seq: SeqId, at_most: usize, wait: bool) -> Result<HandedOver, CacheError> {
        self.check_poison()?;
        let bs = self.manager.config().block_size as usize;
        let full = self.manager.computed(seq)? / bs;
        let Some(d) = &self.disk else {
            return Ok(HandedOver::default());
        };
        let start = d.cursors.get(&seq.raw()).copied();
        if start.is_some_and(|c| c.blocks >= full) || d.stopped.is_some() {
            return Ok(HandedOver::default());
        }
        let name = self.disk_owner(self.manager.namespace(seq)?);
        let d = self.disk.as_mut().expect("checked");
        d.collect(usize::MAX);
        let owner = d.owner(name);
        let root = Cursor { blocks: 0, rec: ROOT };
        // The record at which the last call ended may have been deleted since.
        let mut c = start
            .filter(|c| c.rec == ROOT || d.recs.contains_key(&c.rec))
            .unwrap_or(root);
        let tokens = self.manager.tokens(seq)?;
        let table = self.manager.block_table(seq)?;
        let mut copied = 0;
        while c.blocks < full && d.stopped.is_none() {
            let toks = &tokens[c.blocks * bs..(c.blocks + 1) * bs];
            let rec = match d.child(owner, c.rec, toks) {
                Some(rec) => {
                    d.stats.known_blocks += 1;
                    rec
                }
                None => {
                    if wait && !d.has_room() {
                        d.collect(d.waiting - 1);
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

    /// Waits until all blocks handed over so far are in their files.
    pub fn flush_disk(&mut self) {
        if let Some(d) = &mut self.disk {
            d.collect(0);
        }
    }

    /// After admission: reads the blocks that follow the prefix found so far. Returns the number of tokens restored.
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
        // Those that were found in memory too: their files must not look unused.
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
        let read = self.storage.blocks_from_bytes(&to, &plan, threads);
        let good = self.storage_result(read)?;
        let d = self.disk.as_mut().expect("checked");
        if let Some(&bad) = recs.get(good) {
            d.stats.bad_blocks += 1;
            // The whole file goes, or the next process would find the bad block again and not the one computed instead.
            let segment = d.recs[&bad].segment;
            match plan.files.contains_key(&segment) {
                true => d.delete_segment(segment),
                // Another process has deleted it, or this one has too many files open.
                false => d.forget_segment(segment),
            }
        }
        // The forgotten ones may include some that were read: only their files are needed no more.
        let cids: Vec<u64> = (recs[..good].iter())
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
