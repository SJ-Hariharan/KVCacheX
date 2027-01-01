//! Speculative decoding and multi-branch draft-tree helpers on [`PagedKvCache`].
//!
//! Engines draft `k` candidate tokens (or a tree of candidate branches sharing the verified
//! prefix via zero-copy [`crate::CacheManager::fork`]), verify them in one forward pass, then commit
//! only the accepted prefix and roll back rejected draft tokens atomically. Because KVCacheX
//! tracks exact published blocks and triggers copy-on-write on any truncated cached block,
//! rejected draft K/V never corrupts shared prefix state.

use crate::error::CacheError;
use crate::manager::SeqId;
use crate::storage::{KvStorage, PagedKvCache};

/// Outcome of committing one speculative verification round.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SpeculativeOutcome {
    /// Draft tokens accepted and retained.
    pub accepted: usize,
    /// Draft tokens rejected and rolled back.
    pub rejected: usize,
    /// `accepted / (accepted + rejected)` (1.0 when zero draft tokens were evaluated).
    pub acceptance_rate: f64,
}

impl<S: KvStorage> PagedKvCache<S> {
    /// Appends candidate `draft_tokens` to `seq` (performing copy-on-write if needed) and
    /// returns `draft_start` — the token position where the draft begins.
    pub fn begin_speculative(&mut self, seq: SeqId, draft_tokens: &[u32]) -> Result<usize, CacheError> {
        self.check_poison()?;
        let draft_start = self.manager.len(seq)?;
        self.append_tokens(seq, draft_tokens)?;
        Ok(draft_start)
    }

    /// Commits a speculative verification step: keeps `accepted` draft tokens starting at
    /// `draft_start`, truncates any rejected tail tokens, marks `draft_start + accepted` as
    /// computed (publishing newly completed full blocks), and optionally appends a verified
    /// `bonus_token`.
    pub fn commit_speculative(
        &mut self,
        seq: SeqId,
        draft_start: usize,
        accepted: usize,
        bonus_token: Option<u32>,
    ) -> Result<SpeculativeOutcome, CacheError> {
        self.check_poison()?;
        let len = self.manager.len(seq)?;
        let total_draft = len.checked_sub(draft_start).ok_or(CacheError::InvalidTruncate {
            seq,
            requested: draft_start,
            len,
        })?;
        if accepted > total_draft {
            return Err(CacheError::InvalidTruncate {
                seq,
                requested: draft_start + accepted,
                len,
            });
        }
        let keep_len = draft_start + accepted;
        let rejected = total_draft - accepted;
        if rejected > 0 {
            self.manager.truncate(seq, keep_len)?;
        }
        let computed = self.manager.computed(seq)?;
        if keep_len > computed {
            self.manager.mark_computed(seq, keep_len)?;
        }
        if let Some(tok) = bonus_token {
            self.append_tokens(seq, &[tok])?;
        }
        self.manager.record_speculative(accepted, rejected);
        let acceptance_rate = if total_draft == 0 {
            1.0
        } else {
            accepted as f64 / total_draft as f64
        };
        Ok(SpeculativeOutcome {
            accepted,
            rejected,
            acceptance_rate,
        })
    }

    /// Creates one forked sequence per candidate draft branch sharing `parent`'s verified
    /// prefix (zero block copies until a branch diverges inside a partial tail block).
    /// On error, any branches already created are released cleanly.
    pub fn branch_drafts(&mut self, parent: SeqId, branches: &[&[u32]]) -> Result<Vec<SeqId>, CacheError> {
        self.check_poison()?;
        let mut created = Vec::with_capacity(branches.len());
        for &tokens in branches {
            let child = match self.manager.fork(parent) {
                Ok(id) => id,
                Err(e) => {
                    for id in created {
                        let _ = self.manager.release(id);
                    }
                    return Err(e);
                }
            };
            if let Err(e) = self.append_tokens(child, tokens) {
                let _ = self.manager.release(child);
                for id in created {
                    let _ = self.manager.release(id);
                }
                return Err(e);
            }
            created.push(child);
        }
        Ok(created)
    }

    /// Selects `winner_idx` from `branches`, releases every losing branch, truncates the
    /// winner to `accepted_len`, and marks it computed.
    pub fn select_draft_branch(
        &mut self,
        branches: Vec<SeqId>,
        winner_idx: usize,
        accepted_len: usize,
    ) -> Result<SeqId, CacheError> {
        self.check_poison()?;
        let blen = branches.len();
        if winner_idx >= blen {
            for id in branches {
                let _ = self.manager.release(id);
            }
            return Err(CacheError::PositionOutOfRange {
                seq: SeqId::raw_for_err(),
                pos: winner_idx,
                len: blen,
            });
        }
        let winner = branches[winner_idx];
        for (i, id) in branches.into_iter().enumerate() {
            if i != winner_idx {
                self.manager.release(id)?;
            }
        }
        self.manager.truncate(winner, accepted_len)?;
        let computed = self.manager.computed(winner)?;
        if accepted_len > computed {
            self.manager.mark_computed(winner, accepted_len)?;
        }
        Ok(winner)
    }
}

impl SeqId {
    /// Sentinel used only for error reporting when no specific sequence applies.
    pub(crate) const fn raw_for_err() -> Self {
        SeqId::from_raw_internal(0)
    }
}
