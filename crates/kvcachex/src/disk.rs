//! Content-addressed, SHA-256 checksummed persistent disk tier (Tier 3).
//!
//! Stores evicted (or explicitly flushed) full prefix blocks as atomic `.kvb` files verified
//! on every read for:
//!
//! 1. **Manifest match**: model identity/fingerprint, layer count, width, block size,
//!    head dim, [`StorageFormat`], and [`BlockOrder`].
//! 2. **Exact key match**: `namespace`, `parent_hash`, and exact block `tokens`.
//! 3. **Bit-level integrity**: `SHA256(payload || scales) == payload_sha256`.
//!
//! Corrupted or tampered `.kvb` files are deleted/ignored cleanly as cache misses
//! (`corrupt_blocks` increments) — never silently serving bad K/V. Reopening an existing
//! directory scans all `.kvb` headers to rebuild the index and LRU state (`cold_reloaded_blocks`),
//! giving instant bit-exact prefix reuse across full process restarts.

use std::collections::{BTreeMap, HashMap};
use std::fs::{self, File};
use std::io::{Read, Write};
use std::path::{Path, PathBuf};
use std::time::Instant;

use crate::error::CacheError;
use crate::identity::ModelIdentity;
use crate::manager::{Admission, SeqId};
use crate::pool::ROOT_CID;
use crate::sha256::Sha256;
use crate::storage::{BlockLayout, BlockOrder, CpuKvStorage, KvStorage, PagedKvCache, StorageFormat};

const MANIFEST_MAGIC: &[u8; 8] = b"KVXD0002";
const BLOCK_MAGIC: &[u8; 8] = b"KVXB0002";
const MANIFEST_VERSION: u32 = 2;
const ZERO_HASH: [u8; 32] = [0u8; 32];

/// Counters and occupancy of the persistent disk tier.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct DiskTierStats {
    /// Blocks written to disk.
    pub stored_blocks: u64,
    /// Blocks restored from disk into primary storage.
    pub restored_blocks: u64,
    /// Tokens represented by restored blocks.
    pub restored_tokens: u64,
    /// Stores skipped because the exact content hash was already on disk.
    pub dedup_hits: u64,
    /// Oldest blocks removed from disk due to capacity limit.
    pub evicted_blocks: u64,
    /// Files rejected due to header mismatch, truncation, or SHA-256 checksum failure.
    pub corrupt_blocks: u64,
    /// Total payload+scale bytes written.
    pub write_bytes: u64,
    /// Total payload+scale bytes read.
    pub read_bytes: u64,
    /// Total nanoseconds spent writing blocks.
    pub write_ns: u64,
    /// Total nanoseconds spent reading and verifying blocks.
    pub read_ns: u64,
    /// Valid entries discovered on disk when reopening an existing directory.
    pub cold_reloaded_blocks: u64,
    /// Current number of blocks indexed on disk.
    pub entries: usize,
    /// Configured capacity in blocks.
    pub capacity_blocks: usize,
}

#[derive(Debug, Clone)]
struct DiskEntry {
    path: PathBuf,
    payload_bytes: u64,
    tick: u64,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct Manifest {
    model_fp: [u8; 32],
    layers: u32,
    width: u32,
    block_size: u32,
    head_dim: u32,
    format_tag: u8,
    order_tag: u8,
}

impl Manifest {
    fn encode(&self) -> Vec<u8> {
        let mut out = Vec::with_capacity(62);
        out.extend_from_slice(MANIFEST_MAGIC);
        out.extend_from_slice(&MANIFEST_VERSION.to_le_bytes());
        out.extend_from_slice(&self.model_fp);
        out.extend_from_slice(&self.layers.to_le_bytes());
        out.extend_from_slice(&self.width.to_le_bytes());
        out.extend_from_slice(&self.block_size.to_le_bytes());
        out.extend_from_slice(&self.head_dim.to_le_bytes());
        out.push(self.format_tag);
        out.push(self.order_tag);
        out
    }

    fn decode(bytes: &[u8]) -> Result<Self, String> {
        if bytes.len() != 62 || &bytes[0..8] != MANIFEST_MAGIC {
            return Err("invalid disk tier manifest header".into());
        }
        let ver = u32::from_le_bytes(bytes[8..12].try_into().unwrap());
        if ver != MANIFEST_VERSION {
            return Err(format!("unsupported manifest version {ver}"));
        }
        let mut model_fp = [0u8; 32];
        model_fp.copy_from_slice(&bytes[12..44]);
        let layers = u32::from_le_bytes(bytes[44..48].try_into().unwrap());
        let width = u32::from_le_bytes(bytes[48..52].try_into().unwrap());
        let block_size = u32::from_le_bytes(bytes[52..56].try_into().unwrap());
        let head_dim = u32::from_le_bytes(bytes[56..60].try_into().unwrap());
        let format_tag = bytes[60];
        let order_tag = bytes[61];
        Ok(Manifest {
            model_fp,
            layers,
            width,
            block_size,
            head_dim,
            format_tag,
            order_tag,
        })
    }
}

/// Computes the deterministic chained content hash of one full block.
pub fn chain_hash(model_fp: &[u8; 32], namespace: u64, parent_hash: &[u8; 32], tokens: &[u32]) -> [u8; 32] {
    let mut h = Sha256::new();
    h.update(b"KVXCH002");
    h.update(model_fp);
    h.update_u64_le(namespace);
    h.update(parent_hash);
    h.update_u32_le(tokens.len() as u32);
    for &t in tokens {
        h.update_u32_le(t);
    }
    h.finalize()
}

fn model_fingerprint(
    identity: Option<&ModelIdentity>,
    layout: &BlockLayout,
    format: StorageFormat,
    head_dim: usize,
    order: BlockOrder,
) -> [u8; 32] {
    let mut h = Sha256::new();
    h.update(b"KVXFP002");
    if let Some(id) = identity {
        h.update(id.model.as_bytes());
        h.update(&[0]);
        h.update(id.weights_revision.as_bytes());
        h.update(&[0]);
        h.update_u32_le(id.num_layers);
        h.update_u32_le(id.num_query_heads);
        h.update_u32_le(id.num_kv_heads);
        h.update_u32_le(id.head_dim);
        h.update(id.kv_format.as_bytes());
        h.update(&[0]);
        match &id.position {
            crate::identity::PositionEncoding::Rope {
                theta_bits,
                scaling,
                rotary_dims,
            } => {
                h.update(&[1]);
                h.update_u64_le(*theta_bits);
                h.update_u32_le(*rotary_dims);
                if let Some(s) = scaling {
                    h.update(s.as_bytes());
                }
            }
            crate::identity::PositionEncoding::None => h.update(&[0]),
            crate::identity::PositionEncoding::Other(s) => {
                h.update(&[2]);
                h.update(s.as_bytes());
            }
        }
        h.update_u32_le(id.attention_window.unwrap_or(u32::MAX));
        h.update(id.tokenizer.as_bytes());
    }
    h.update_u32_le(layout.layers as u32);
    h.update_u32_le(layout.width as u32);
    h.update_u32_le(layout.block_size as u32);
    h.update_u32_le(head_dim as u32);
    h.update(&[format.tag(), order.tag()]);
    h.finalize()
}

/// Persistent content-addressed block store on the local filesystem.
#[derive(Debug)]
pub struct DiskTier {
    dir: PathBuf,
    manifest: Manifest,
    capacity_blocks: usize,
    index: HashMap<[u8; 32], DiskEntry>,
    lru: BTreeMap<u64, [u8; 32]>,
    tick: u64,
    total_bytes: usize,
    /// Maps live-process content ids to their deterministic chain hashes so evictions can
    /// persist blocks at any depth without walking from root.
    hash_by_cid: HashMap<u64, [u8; 32]>,
    stats: DiskTierStats,
}

impl DiskTier {
    /// Opens or creates a disk tier directory, validating the manifest if one already exists
    /// and scanning existing `.kvb` blocks to populate the cold-reloaded index.
    fn open(dir: PathBuf, manifest: Manifest, capacity_blocks: usize) -> Result<Self, CacheError> {
        fs::create_dir_all(&dir).map_err(|e| CacheError::Disk(format!("create dir: {e}")))?;
        let manifest_path = dir.join("manifest.kvx");
        if manifest_path.exists() {
            let bytes =
                fs::read(&manifest_path).map_err(|e| CacheError::Disk(format!("read manifest: {e}")))?;
            let existing = Manifest::decode(&bytes).map_err(CacheError::Disk)?;
            if existing != manifest {
                return Err(CacheError::Disk(
                    "disk tier manifest mismatch (model/weights/format/order/layout differs)".into(),
                ));
            }
        } else {
            let tmp = dir.join("manifest.kvx.tmp");
            {
                let mut f =
                    File::create(&tmp).map_err(|e| CacheError::Disk(format!("create manifest: {e}")))?;
                f.write_all(&manifest.encode())
                    .map_err(|e| CacheError::Disk(format!("write manifest: {e}")))?;
                f.sync_all()
                    .map_err(|e| CacheError::Disk(format!("sync manifest: {e}")))?;
            }
            fs::rename(&tmp, &manifest_path)
                .map_err(|e| CacheError::Disk(format!("rename manifest: {e}")))?;
        }

        let mut tier = DiskTier {
            dir,
            manifest,
            capacity_blocks,
            index: HashMap::new(),
            lru: BTreeMap::new(),
            tick: 0,
            total_bytes: 0,
            hash_by_cid: HashMap::new(),
            stats: DiskTierStats {
                capacity_blocks,
                ..DiskTierStats::default()
            },
        };
        tier.scan_existing()?;
        Ok(tier)
    }

    fn scan_existing(&mut self) -> Result<(), CacheError> {
        let rd = fs::read_dir(&self.dir).map_err(|e| CacheError::Disk(format!("read dir: {e}")))?;
        for entry in rd {
            let entry = entry.map_err(|e| CacheError::Disk(format!("dir entry: {e}")))?;
            let path = entry.path();
            if path.extension().and_then(|e| e.to_str()) != Some("kvb") {
                continue;
            }
            match read_header_only(&path, &self.manifest) {
                Ok((hash, payload_bytes)) => {
                    let expected_name = format!("{}.kvb", Sha256::to_hex(&hash));
                    if path.file_name().and_then(|n| n.to_str()) != Some(expected_name.as_str()) {
                        self.stats.corrupt_blocks += 1;
                        continue;
                    }
                    self.tick += 1;
                    self.total_bytes += payload_bytes as usize;
                    self.lru.insert(self.tick, hash);
                    self.index.insert(
                        hash,
                        DiskEntry {
                            path,
                            payload_bytes,
                            tick: self.tick,
                        },
                    );
                    self.stats.cold_reloaded_blocks += 1;
                }
                Err(_) => {
                    self.stats.corrupt_blocks += 1;
                }
            }
        }
        Ok(())
    }

    /// Returns statistics and current occupancy.
    pub fn stats(&self) -> DiskTierStats {
        DiskTierStats {
            entries: self.index.len(),
            capacity_blocks: self.capacity_blocks,
            ..self.stats
        }
    }

    /// Total payload+scale bytes currently stored on disk.
    pub fn bytes(&self) -> usize {
        self.total_bytes
    }

    /// Directory backing this disk tier.
    pub fn dir(&self) -> &Path {
        &self.dir
    }

    /// Records chain hashes for an entire sequence's published prefix.
    pub(crate) fn record_sequence_hashes(
        &mut self,
        namespace: u64,
        tokens: &[u32],
        published_cids: &[u64],
        block_size: usize,
    ) {
        let mut parent_hash = ZERO_HASH;
        for (b, &cid) in published_cids.iter().enumerate() {
            let chunk = &tokens[b * block_size..(b + 1) * block_size];
            let h = chain_hash(&self.manifest.model_fp, namespace, &parent_hash, chunk);
            self.hash_by_cid.insert(cid, h);
            parent_hash = h;
        }
    }

    fn touch(&mut self, hash: &[u8; 32]) {
        if let Some(e) = self.index.get_mut(hash) {
            self.lru.remove(&e.tick);
            self.tick += 1;
            e.tick = self.tick;
            self.lru.insert(self.tick, *hash);
        }
    }

    fn evict_lru_one(&mut self) {
        let Some((&tick, &hash)) = self.lru.first_key_value() else {
            return;
        };
        self.lru.remove(&tick);
        if let Some(e) = self.index.remove(&hash) {
            self.total_bytes = self.total_bytes.saturating_sub(e.payload_bytes as usize);
            let _ = fs::remove_file(&e.path);
            self.stats.evicted_blocks += 1;
        }
    }

    /// Writes a block atomically (`.tmp` -> `sync_all` -> `rename`).
    pub fn put(
        &mut self,
        namespace: u64,
        parent_hash: &[u8; 32],
        tokens: &[u32],
        payload: &[u8],
        scales: &[u8],
    ) -> Result<[u8; 32], CacheError> {
        let t0 = Instant::now();
        let hash = chain_hash(&self.manifest.model_fp, namespace, parent_hash, tokens);
        if self.index.contains_key(&hash) {
            self.touch(&hash);
            self.stats.dedup_hits += 1;
            return Ok(hash);
        }
        if self.capacity_blocks == 0 {
            return Ok(hash);
        }
        while self.index.len() >= self.capacity_blocks {
            self.evict_lru_one();
        }
        let hex = Sha256::to_hex(&hash);
        let final_path = self.dir.join(format!("{hex}.kvb"));
        let tmp_path = self.dir.join(format!("{hex}.tmp"));

        let mut csum = Sha256::new();
        csum.update(payload);
        csum.update(scales);
        let payload_sha = csum.finalize();

        {
            let mut f =
                File::create(&tmp_path).map_err(|e| CacheError::Disk(format!("create block tmp: {e}")))?;
            f.write_all(BLOCK_MAGIC)
                .and_then(|()| f.write_all(&namespace.to_le_bytes()))
                .and_then(|()| f.write_all(parent_hash))
                .and_then(|()| f.write_all(&(tokens.len() as u32).to_le_bytes()))
                .map_err(|e| CacheError::Disk(format!("write header: {e}")))?;
            for &t in tokens {
                f.write_all(&t.to_le_bytes())
                    .map_err(|e| CacheError::Disk(format!("write token: {e}")))?;
            }
            f.write_all(&(payload.len() as u64).to_le_bytes())
                .and_then(|()| f.write_all(&(scales.len() as u64).to_le_bytes()))
                .and_then(|()| f.write_all(&payload_sha))
                .and_then(|()| f.write_all(payload))
                .and_then(|()| f.write_all(scales))
                .map_err(|e| CacheError::Disk(format!("write payload: {e}")))?;
            f.sync_all()
                .map_err(|e| CacheError::Disk(format!("sync block: {e}")))?;
        }
        fs::rename(&tmp_path, &final_path).map_err(|e| CacheError::Disk(format!("rename block: {e}")))?;

        let stored_bytes = (payload.len() + scales.len()) as u64;
        self.tick += 1;
        self.total_bytes += stored_bytes as usize;
        self.lru.insert(self.tick, hash);
        self.index.insert(
            hash,
            DiskEntry {
                path: final_path,
                payload_bytes: stored_bytes,
                tick: self.tick,
            },
        );
        self.stats.stored_blocks += 1;
        self.stats.write_bytes += stored_bytes;
        self.stats.write_ns += t0.elapsed().as_nanos().min(u64::MAX as u128) as u64;
        Ok(hash)
    }

    /// Reads and verifies a block from disk (exact tokens + SHA-256 payload digest).
    /// Returns `Ok(None)` on miss or detected corruption (corrupt entry is removed cleanly).
    #[allow(clippy::type_complexity)]
    pub fn get(
        &mut self,
        namespace: u64,
        parent_hash: &[u8; 32],
        tokens: &[u32],
    ) -> Result<Option<([u8; 32], Vec<u8>, Vec<u8>)>, CacheError> {
        let t0 = Instant::now();
        let hash = chain_hash(&self.manifest.model_fp, namespace, parent_hash, tokens);
        let Some(entry) = self.index.get(&hash) else {
            return Ok(None);
        };
        let path = entry.path.clone();
        let res = read_and_verify_block(&path, namespace, parent_hash, tokens);
        match res {
            Ok((payload, scales)) => {
                let bytes = (payload.len() + scales.len()) as u64;
                self.touch(&hash);
                self.stats.read_bytes += bytes;
                self.stats.read_ns += t0.elapsed().as_nanos().min(u64::MAX as u128) as u64;
                Ok(Some((hash, payload, scales)))
            }
            Err(_) => {
                // Reject corrupted/tampered file cleanly as a miss.
                if let Some(removed) = self.index.remove(&hash) {
                    self.lru.remove(&removed.tick);
                    self.total_bytes = self.total_bytes.saturating_sub(removed.payload_bytes as usize);
                }
                let _ = fs::remove_file(&path);
                self.stats.corrupt_blocks += 1;
                Ok(None)
            }
        }
    }

    /// Persists an evicted entry given its `cid` chain metadata (if parent hash is known).
    pub(crate) fn put_by_cid(
        &mut self,
        namespace: u64,
        parent_cid: u64,
        cid: u64,
        tokens: &[u32],
        payload: &[u8],
        scales: &[u8],
    ) -> Result<(), CacheError> {
        let parent_hash = if parent_cid == ROOT_CID {
            ZERO_HASH
        } else if let Some(&ph) = self.hash_by_cid.get(&parent_cid) {
            ph
        } else {
            return Ok(());
        };
        let h = self.put(namespace, &parent_hash, tokens, payload, scales)?;
        self.hash_by_cid.insert(cid, h);
        Ok(())
    }

    /// Clears all entries from disk and memory.
    pub fn clear(&mut self) {
        for (_, entry) in self.index.drain() {
            let _ = fs::remove_file(&entry.path);
        }
        self.lru.clear();
        self.hash_by_cid.clear();
        self.total_bytes = 0;
    }

    /// Returns the path of the `.kvb` file for `(namespace, parent_hash, tokens)` if present.
    pub fn block_path(&self, namespace: u64, parent_hash: &[u8; 32], tokens: &[u32]) -> Option<&Path> {
        let hash = chain_hash(&self.manifest.model_fp, namespace, parent_hash, tokens);
        self.index.get(&hash).map(|e| e.path.as_path())
    }

    /// Returns this disk tier's model fingerprint.
    pub fn model_fingerprint(&self) -> &[u8; 32] {
        &self.manifest.model_fp
    }
}

fn read_header_only(path: &Path, manifest: &Manifest) -> Result<([u8; 32], u64), String> {
    let mut f = File::open(path).map_err(|e| e.to_string())?;
    let mut magic = [0u8; 8];
    f.read_exact(&mut magic).map_err(|e| e.to_string())?;
    if &magic != BLOCK_MAGIC {
        return Err("bad block magic".into());
    }
    let mut ns_b = [0u8; 8];
    let mut parent_hash = [0u8; 32];
    let mut tc_b = [0u8; 4];
    f.read_exact(&mut ns_b).map_err(|e| e.to_string())?;
    f.read_exact(&mut parent_hash).map_err(|e| e.to_string())?;
    f.read_exact(&mut tc_b).map_err(|e| e.to_string())?;
    let namespace = u64::from_le_bytes(ns_b);
    let token_count = u32::from_le_bytes(tc_b);
    if token_count != manifest.block_size {
        return Err("block size mismatch".into());
    }
    let mut tok_bytes = vec![0u8; token_count as usize * 4];
    f.read_exact(&mut tok_bytes).map_err(|e| e.to_string())?;
    let tokens: Vec<u32> = tok_bytes
        .as_chunks::<4>()
        .0
        .iter()
        .map(|&c| u32::from_le_bytes(c))
        .collect();
    let mut plen_b = [0u8; 8];
    let mut slen_b = [0u8; 8];
    f.read_exact(&mut plen_b).map_err(|e| e.to_string())?;
    f.read_exact(&mut slen_b).map_err(|e| e.to_string())?;
    let payload_len = u64::from_le_bytes(plen_b);
    let scales_len = u64::from_le_bytes(slen_b);
    let expected_size = 8 + 8 + 32 + 4 + (token_count as u64 * 4) + 8 + 8 + 32 + payload_len + scales_len;
    let actual_size = f.metadata().map_err(|e| e.to_string())?.len();
    if actual_size != expected_size {
        return Err("truncated block file".into());
    }
    let hash = chain_hash(&manifest.model_fp, namespace, &parent_hash, &tokens);
    Ok((hash, payload_len + scales_len))
}

fn read_and_verify_block(
    path: &Path,
    want_ns: u64,
    want_parent: &[u8; 32],
    want_tokens: &[u32],
) -> Result<(Vec<u8>, Vec<u8>), String> {
    let mut f = File::open(path).map_err(|e| e.to_string())?;
    let mut magic = [0u8; 8];
    f.read_exact(&mut magic).map_err(|e| e.to_string())?;
    if &magic != BLOCK_MAGIC {
        return Err("bad block magic".into());
    }
    let mut ns_b = [0u8; 8];
    let mut parent_hash = [0u8; 32];
    let mut tc_b = [0u8; 4];
    f.read_exact(&mut ns_b).map_err(|e| e.to_string())?;
    f.read_exact(&mut parent_hash).map_err(|e| e.to_string())?;
    f.read_exact(&mut tc_b).map_err(|e| e.to_string())?;
    if u64::from_le_bytes(ns_b) != want_ns || &parent_hash != want_parent {
        return Err("key mismatch".into());
    }
    let token_count = u32::from_le_bytes(tc_b) as usize;
    if token_count != want_tokens.len() {
        return Err("token count mismatch".into());
    }
    let mut tok_bytes = vec![0u8; token_count * 4];
    f.read_exact(&mut tok_bytes).map_err(|e| e.to_string())?;
    for (&chunk, &want) in tok_bytes.as_chunks::<4>().0.iter().zip(want_tokens) {
        if u32::from_le_bytes(chunk) != want {
            return Err("token mismatch".into());
        }
    }
    let mut plen_b = [0u8; 8];
    let mut slen_b = [0u8; 8];
    let mut want_sha = [0u8; 32];
    f.read_exact(&mut plen_b).map_err(|e| e.to_string())?;
    f.read_exact(&mut slen_b).map_err(|e| e.to_string())?;
    f.read_exact(&mut want_sha).map_err(|e| e.to_string())?;
    let plen = u64::from_le_bytes(plen_b) as usize;
    let slen = u64::from_le_bytes(slen_b) as usize;
    let mut payload = vec![0u8; plen];
    let mut scales = vec![0u8; slen];
    f.read_exact(&mut payload).map_err(|e| e.to_string())?;
    f.read_exact(&mut scales).map_err(|e| e.to_string())?;
    let mut csum = Sha256::new();
    csum.update(&payload);
    csum.update(&scales);
    if csum.finalize() != want_sha {
        return Err("SHA-256 checksum mismatch".into());
    }
    Ok((payload, scales))
}

impl PagedKvCache<CpuKvStorage> {
    /// Attaches a persistent SHA-256 checksummed disk tier at `dir` with `capacity_blocks`.
    ///
    /// Reopening an existing directory validates the model/format/order manifest and reloads
    /// previously persisted blocks into the index for instant bit-exact reuse after restarts.
    pub fn enable_disk_tier(
        &mut self,
        dir: impl AsRef<Path>,
        capacity_blocks: usize,
    ) -> Result<(), CacheError> {
        self.check_poison()?;
        let layout = *self.storage.layout();
        let format = self.storage.format();
        let head_dim = self.storage.head_dim();
        let order = self.storage.order();
        let model_fp = model_fingerprint(
            self.identity().map(|r| r.model()),
            &layout,
            format,
            head_dim,
            order,
        );
        let manifest = Manifest {
            model_fp,
            layers: layout.layers as u32,
            width: layout.width as u32,
            block_size: layout.block_size as u32,
            head_dim: head_dim as u32,
            format_tag: format.tag(),
            order_tag: order.tag(),
        };
        let tier = DiskTier::open(dir.as_ref().to_path_buf(), manifest, capacity_blocks)?;
        self.manager.set_record_evictions(true);
        self.disk = Some(tier);
        Ok(())
    }

    /// Returns a reference to the persistent disk tier, if enabled.
    pub fn disk_tier(&self) -> Option<&DiskTier> {
        self.disk.as_ref()
    }

    /// Returns a mutable reference to the persistent disk tier, if enabled.
    pub fn disk_tier_mut(&mut self) -> Option<&mut DiskTier> {
        self.disk.as_mut()
    }

    /// Flushes all currently cached blocks in primary (for live `seqs`) and host tier to disk.
    /// Returns the number of blocks inspected/flushed.
    pub fn flush_cached_to_disk(&mut self) -> Result<usize, CacheError> {
        self.check_poison()?;
        if self.disk.is_none() {
            return Ok(0);
        }
        let mut flushed = 0usize;
        // Flush any resident cached host-tier entries first.
        if let Some(host) = self.host.as_ref() {
            let entries = host.exportable_entries();
            for (slot_idx, ns, parent_cid, cid, tokens) in entries {
                let (payload, scales) = host
                    .store_ref()
                    .export_block_raw(crate::pool::BlockId::physical(slot_idx as u32))?;
                if let Some(d) = self.disk.as_mut() {
                    d.put_by_cid(ns, parent_cid, cid, &tokens, &payload, &scales)?;
                    flushed += 1;
                }
            }
        }
        Ok(flushed)
    }

    /// Persists a single published sequence's full computed blocks directly to disk (ideal before
    /// shutdown or checkpointing).
    pub fn persist_sequence_to_disk(&mut self, seq: SeqId) -> Result<usize, CacheError> {
        self.check_poison()?;
        if self.disk.is_none() {
            return Ok(0);
        }
        let bs = self.manager.config().block_size as usize;
        let ns = self.manager.namespace(seq)?;
        let blocks: Vec<_> = self.manager.block_table(seq)?.to_vec();
        let computed = self.manager.computed(seq)?;
        let tokens: Vec<u32> = self.manager.tokens(seq)?.to_vec();
        let full = computed / bs;
        let mut parent_hash = ZERO_HASH;
        let mut count = 0usize;
        for (b, &bid) in blocks.iter().enumerate().take(full) {
            let chunk = &tokens[b * bs..(b + 1) * bs];
            let (payload, scales) = self.storage.export_block_raw(bid)?;
            let d = self.disk.as_mut().expect("checked");
            let h = d.put(ns, &parent_hash, chunk, &payload, &scales)?;
            if let Some(cid) = self.manager.pool().cached_cid(bid.index()) {
                d.hash_by_cid.insert(cid, h);
            }
            parent_hash = h;
            count += 1;
        }
        Ok(count)
    }
}

impl<S: KvStorage> PagedKvCache<S> {
    /// After primary and host lookup, restores consecutive full prompt blocks from the disk tier.
    pub(crate) fn restore_from_disk(&mut self, adm: &Admission, namespace: u64) -> Result<usize, CacheError> {
        if self.disk.is_none() || !self.manager.config().enable_prefix_caching {
            return Ok(0);
        }
        let seq = adm.seq;
        let bs = self.manager.config().block_size as usize;
        let len = self.manager.len(seq)?;
        let (_, published) = self.manager.prefix_chain(seq)?;
        if published * bs != adm.cached_tokens {
            return Ok(0);
        }
        // Compute parent_hash up to `published` from the sequence's own tokens.
        let tokens = self.manager.tokens(seq)?.to_vec();
        let model_fp = self.disk.as_ref().expect("checked").manifest.model_fp;
        let mut parent_hash = ZERO_HASH;
        for b in 0..published {
            parent_hash = chain_hash(&model_fp, namespace, &parent_hash, &tokens[b * bs..(b + 1) * bs]);
        }

        let mut restored = 0usize;
        let mut b = published;
        while (b + 1) * bs <= len {
            let chunk = &tokens[b * bs..(b + 1) * bs];
            let found = self
                .disk
                .as_mut()
                .expect("checked")
                .get(namespace, &parent_hash, chunk)?;
            let Some((h, payload, scales)) = found else {
                break;
            };
            let (block, _) = self.manager.writable_slot(seq, b * bs)?;
            if let Err(e) = self
                .storage_mut()
                .import_block_raw_for_disk(block, &payload, &scales)
            {
                if e.is_fatal() {
                    self.storage_result::<()>(Err(e))?;
                }
                break;
            }
            parent_hash = h;
            restored += 1;
            b += 1;
        }
        if restored == 0 {
            return Ok(0);
        }
        self.manager.publish_restored_fresh(seq, restored)?;
        let cids = self.manager.published_cids(seq)?.to_vec();
        let d = self.disk.as_mut().expect("checked");
        d.record_sequence_hashes(namespace, &tokens, &cids, bs);
        d.stats.restored_blocks += restored as u64;
        d.stats.restored_tokens += (restored * bs) as u64;
        Ok(restored * bs)
    }
}
