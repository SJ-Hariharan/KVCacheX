//! Engine execution plans compatible with FlashInfer (CSR) and vLLM (dense block tables).
//!
//! [`PagedBatchPlan::build`] walks a batch of `(SeqId, query_tokens)` once and emits both
//! layouts simultaneously so any attention backend can consume them directly.

use crate::error::CacheError;
use crate::manager::{CacheManager, SeqId};

/// Combined FlashInfer CSR and vLLM dense batch-attention execution plan.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PagedBatchPlan {
    /// Block size in tokens.
    pub block_size: usize,
    /// Number of sequences in the batch.
    pub batch_size: usize,
    // ---- FlashInfer CSR fields ----
    /// Query/output token offsets (`len == batch_size + 1`).
    pub qo_indptr: Vec<i32>,
    /// Block-table page offsets (`len == batch_size + 1`).
    pub kv_indptr: Vec<i32>,
    /// Flat physical block indices across the batch.
    pub kv_page_indices: Vec<i32>,
    /// Valid token count in the last block of each sequence (`1..=block_size`, or 0 if empty).
    pub kv_last_page_len: Vec<i32>,
    // ---- vLLM dense fields ----
    /// Dense padded block table (`batch_size * max_blocks_per_seq`, padded with `-1`).
    pub block_tables: Vec<i32>,
    /// Width of each row in `block_tables`.
    pub max_blocks_per_seq: usize,
    /// Total context length (in tokens) of each sequence.
    pub context_lens: Vec<i32>,
    /// Physical flat slot (`block * block_size + offset`) for every query token in the batch.
    pub slot_mapping: Vec<i32>,
}

impl PagedBatchPlan {
    /// Builds a validated batch plan from `manager` for `batch = &[(seq, query_tokens)]`.
    pub fn build(manager: &CacheManager, batch: &[(SeqId, usize)]) -> Result<Self, CacheError> {
        let bs = manager.config().block_size as usize;
        let batch_size = batch.len();
        let mut qo_indptr = Vec::with_capacity(batch_size + 1);
        let mut kv_indptr = Vec::with_capacity(batch_size + 1);
        let mut kv_page_indices = Vec::new();
        let mut kv_last_page_len = Vec::with_capacity(batch_size);
        let mut context_lens = Vec::with_capacity(batch_size);
        let mut slot_mapping = Vec::new();
        let mut tables = Vec::with_capacity(batch_size);
        let mut max_blocks_per_seq = 0usize;

        qo_indptr.push(0);
        kv_indptr.push(0);
        let mut qo_acc = 0i32;
        let mut kv_acc = 0i32;

        for &(seq, q_len) in batch {
            let seq_len = manager.len(seq)?;
            let table = manager.block_table(seq)?;
            if q_len > seq_len {
                return Err(CacheError::PositionOutOfRange {
                    seq,
                    pos: q_len.saturating_sub(1),
                    len: seq_len,
                });
            }
            let num_blocks = table.len();
            max_blocks_per_seq = max_blocks_per_seq.max(num_blocks);
            for &b in table {
                kv_page_indices.push(b.index() as i32);
            }
            let last_len = if seq_len == 0 { 0 } else { ((seq_len - 1) % bs) + 1 };
            kv_last_page_len.push(last_len as i32);
            context_lens.push(seq_len as i32);
            qo_acc += q_len as i32;
            kv_acc += num_blocks as i32;
            qo_indptr.push(qo_acc);
            kv_indptr.push(kv_acc);

            let q_start = seq_len - q_len;
            for pos in q_start..seq_len {
                let b = table[pos / bs].index() as usize;
                let off = pos % bs;
                slot_mapping.push((b * bs + off) as i32);
            }
            tables.push(table);
        }

        let mut block_tables = vec![-1i32; batch_size * max_blocks_per_seq];
        for (row, table) in tables.iter().enumerate() {
            for (col, &b) in table.iter().enumerate() {
                block_tables[row * max_blocks_per_seq + col] = b.index() as i32;
            }
        }

        Ok(PagedBatchPlan {
            block_size: bs,
            batch_size,
            qo_indptr,
            kv_indptr,
            kv_page_indices,
            kv_last_page_len,
            block_tables,
            max_blocks_per_seq,
            context_lens,
            slot_mapping,
        })
    }
}
