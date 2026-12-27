use std::fmt;

use crate::manager::{PinId, SeqId};
use crate::storage::StorageError;
use crate::swap::SwappedSeqId;

/// Errors returned by [`crate::CacheManager`] and [`crate::PagedKvCache`].
/// A failed operation leaves the manager unchanged.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum CacheError {
    /// Not enough free blocks. `needed` counts blocks the operation must take from the free
    /// queue (fresh blocks plus cached free blocks it would revive).
    OutOfBlocks {
        /// Blocks required by the failed operation.
        needed: u32,
        /// Blocks available to that operation.
        available: u32,
    },
    /// The sequence handle does not identify a live sequence.
    UnknownSequence(SeqId),
    /// The pin handle does not identify an active prefix pin.
    UnknownPin(PinId),
    /// The swapped sequence handle does not identify a swapped-out sequence.
    UnknownSwappedSequence(SwappedSeqId),
    /// Live swap tier does not have enough capacity for the sequence.
    SwapCapacityExceeded {
        /// Blocks required in the swap tier.
        needed: usize,
        /// Blocks currently free in the swap tier.
        available: usize,
    },
    /// `mark_computed` went backwards or past the sequence length.
    InvalidComputed {
        /// Affected sequence.
        seq: SeqId,
        /// Requested computed-token count.
        requested: usize,
        /// Previously recorded computed-token count.
        computed: usize,
        /// Current sequence length in tokens.
        len: usize,
    },
    /// `truncate` requested a length past the sequence's current length.
    InvalidTruncate {
        /// Affected sequence.
        seq: SeqId,
        /// Requested new length.
        requested: usize,
        /// Current sequence length.
        len: usize,
    },
    /// `fork` requires all tokens of the parent to be computed, so the child never shares
    /// a block that is still being written.
    NotFullyComputed {
        /// Parent sequence that could not be forked.
        seq: SeqId,
        /// Number of computed tokens.
        computed: usize,
        /// Sequence length in tokens.
        len: usize,
    },
    /// Position is outside the sequence.
    PositionOutOfRange {
        /// Affected sequence.
        seq: SeqId,
        /// Requested token position.
        pos: usize,
        /// Sequence length in tokens.
        len: usize,
    },
    /// Write to a position whose KV is already computed (it may be shared).
    ReadOnlyPosition {
        /// Affected sequence.
        seq: SeqId,
        /// Computed token position that cannot be overwritten.
        pos: usize,
    },
    /// The storage backend rejected or failed an operation.
    Storage(StorageError),
    /// Persistent disk tier error (I/O failure or manifest mismatch).
    Disk(String),
    /// An earlier fatal storage error poisoned the cache; its contents cannot be trusted.
    Poisoned(StorageError),
    /// Cache identity check failed ([`crate::identity`]).
    Identity(crate::identity::IdentityError),
    /// Storage shape does not match the cache configuration.
    StorageMismatch {
        /// Block size reported by storage, in token slots.
        storage_block_size: usize,
        /// Number of blocks reported by storage.
        storage_blocks: usize,
        /// Configured block size, in token slots.
        config_block_size: usize,
        /// Configured block count.
        config_blocks: usize,
    },
}

impl fmt::Display for CacheError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            CacheError::OutOfBlocks { needed, available } => {
                write!(f, "out of KV blocks: need {needed}, {available} available")
            }
            CacheError::UnknownSequence(s) => write!(f, "unknown sequence {s}"),
            CacheError::UnknownPin(p) => write!(f, "unknown pin {p}"),
            CacheError::UnknownSwappedSequence(s) => write!(f, "unknown swapped sequence {s}"),
            CacheError::SwapCapacityExceeded { needed, available } => {
                write!(
                    f,
                    "swap tier full: need {needed} blocks, {available} available"
                )
            }
            CacheError::InvalidComputed {
                seq,
                requested,
                computed,
                len,
            } => write!(
                f,
                "invalid computed count {requested} for {seq} (computed {computed}, len {len})"
            ),
            CacheError::InvalidTruncate {
                seq,
                requested,
                len,
            } => write!(
                f,
                "cannot truncate {seq} to {requested} tokens (current len {len})"
            ),
            CacheError::NotFullyComputed { seq, computed, len } => {
                write!(f, "cannot fork {seq}: only {computed}/{len} tokens computed")
            }
            CacheError::PositionOutOfRange { seq, pos, len } => {
                write!(f, "position {pos} out of range for {seq} (len {len})")
            }
            CacheError::ReadOnlyPosition { seq, pos } => {
                write!(
                    f,
                    "position {pos} of {seq} is already computed and read-only"
                )
            }
            CacheError::Storage(e) => write!(f, "storage: {e}"),
            CacheError::Disk(m) => write!(f, "disk tier: {m}"),
            CacheError::Poisoned(e) => write!(f, "cache poisoned by earlier storage failure: {e}"),
            CacheError::Identity(e) => write!(f, "identity: {e}"),
            CacheError::StorageMismatch {
                storage_block_size,
                storage_blocks,
                config_block_size,
                config_blocks,
            } => write!(
                f,
                "storage has {storage_blocks} blocks of {storage_block_size}, config needs {config_blocks} of {config_block_size}"
            ),
        }
    }
}

impl std::error::Error for CacheError {}

impl From<StorageError> for CacheError {
    fn from(e: StorageError) -> Self {
        CacheError::Storage(e)
    }
}
