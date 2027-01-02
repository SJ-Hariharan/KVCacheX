//! Cache identity: what must match for two requests to share KV.
//!
//! The same token ids produce the same K/V only if *everything* that feeds the K/V projection is
//! the same. KVCacheX splits that into two parts:
//!
//! * [`ModelIdentity`]: fixed for a whole cache: model and weight revision, layer/head layout,
//!   head dim, stored KV format, position encoding (RoPE base and scaling), attention type and
//!   window, tokenizer. A cache serves exactly one model identity, set before its first sequence.
//!   Change the weights → build a new cache.
//! * [`RequestIdentity`]: varies per request: tenant / security boundary, adapter (LoRA) id, and
//!   an opaque salt for anything else that changes K/V for the same tokens (multimodal inputs,
//!   a system-level secret, prompt-injection isolation). Requests share KV only if their request
//!   identities are **equal**.
//!
//! [`NamespaceRegistry`] interns request identities into the `u64` namespaces the prefix index
//! uses. Interning is exact (a map from the full identity to a sequential id), so two different
//! identities can never get the same namespace, however their hashes collide. Interned namespaces
//! are allocated from `REGISTRY_NAMESPACE_BASE` upward; when a [`crate::PagedKvCache`] has a
//! registry, raw namespaces at or above that base are rejected, so hand-picked and interned
//! namespaces cannot alias.
//!
//! What callers must supply is documented on each field. Anything they leave out is assumed
//! equal: for example a caller that serves two LoRA adapters but never sets `adapter` lets
//! requests of the two adapters share KV, which is **wrong**. See `docs/security.md`.

use std::collections::HashMap;
use std::fmt;

use crate::geometry::ModelGeometry;

/// First namespace handed out by a [`NamespaceRegistry`].
pub const REGISTRY_NAMESPACE_BASE: u64 = 1 << 63;

/// Position encoding, as far as it changes stored K.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub enum PositionEncoding {
    /// Rotary embeddings applied to K before caching. `theta_bits` is `f64::to_bits` of the base,
    /// `scaling` names any scaling scheme with its parameters (e.g. `"llama3:8.0:1.0:4.0:8192"`),
    /// `rotary_dims` is how many dims are rotated (`head_dim` for full rotation).
    Rope {
        /// Bit representation of the RoPE base as an `f64`.
        theta_bits: u64,
        /// Optional scaling scheme name and parameters.
        scaling: Option<String>,
        /// Number of dimensions rotated per head.
        rotary_dims: u32,
    },
    /// No position information in K (ALiBi, or position added elsewhere).
    None,
    /// Anything else, described by the caller.
    Other(String),
}

impl PositionEncoding {
    /// Describes unscaled RoPE with the supplied base and rotated dimensions.
    pub fn rope(theta: f64, rotary_dims: u32) -> Self {
        PositionEncoding::Rope {
            theta_bits: theta.to_bits(),
            scaling: None,
            rotary_dims,
        }
    }
}

/// Fixed per cache: see the module docs.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct ModelIdentity {
    /// Model name, e.g. `"meta-llama/Llama-3.2-1B"`.
    pub model: String,
    /// Exact weight revision (commit hash or file checksum), not a mutable tag like `main`.
    pub weights_revision: String,
    /// Transformer layer count.
    pub num_layers: u32,
    /// Query head count.
    pub num_query_heads: u32,
    /// Key/value head count.
    pub num_kv_heads: u32,
    /// Elements per head.
    pub head_dim: u32,
    /// Stored KV format, e.g. `"f32"`, `"f16"`, `"int8-absmax-token-head"`.
    pub kv_format: String,
    /// Position encoding that affects cached keys.
    pub position: PositionEncoding,
    /// Sliding attention window, if any (`None` = full causal).
    pub attention_window: Option<u32>,
    /// Tokenizer name and revision: the same text tokenized differently is a different prompt,
    /// and token ids from different vocabularies must never be compared.
    pub tokenizer: String,
}

impl ModelIdentity {
    /// Checks the identity's layout against the geometry a cache was built for.
    pub fn check_geometry(&self, g: &ModelGeometry) -> Result<(), IdentityError> {
        let got = (
            self.num_layers,
            self.num_query_heads,
            self.num_kv_heads,
            self.head_dim,
        );
        let want = (g.num_layers, g.num_query_heads, g.num_kv_heads, g.head_dim);
        if got != want {
            return Err(IdentityError::GeometryMismatch(format!(
                "identity (layers, q heads, kv heads, head_dim) = {got:?}, cache geometry = {want:?}"
            )));
        }
        Ok(())
    }
}

/// Varies per request: see the module docs.
#[derive(Debug, Clone, PartialEq, Eq, Hash, Default)]
pub struct RequestIdentity {
    /// Security boundary. Requests of different tenants never share KV (prefix-cache timing is
    /// observable, so sharing across tenants leaks whether a prompt prefix was seen).
    pub tenant: String,
    /// Adapter (LoRA) id and revision, if the K/V projections are adapted.
    pub adapter: Option<String>,
    /// Opaque bytes for anything else that changes K/V for identical tokens (hash of multimodal
    /// inputs, a per-deployment secret salt). Compared exactly.
    pub salt: Vec<u8>,
}

/// Errors from identity checks.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum IdentityError {
    /// The request was made for a different model identity than the cache serves.
    ModelMismatch,
    /// The identity's layout does not match the cache geometry.
    GeometryMismatch(String),
    /// A raw namespace collides with the registry's range.
    ReservedNamespace(u64),
    /// The registry ran out of namespaces (2^63 identities).
    Exhausted,
    /// The cache already has an identity or has admitted sequences.
    AlreadyInUse,
}

impl fmt::Display for IdentityError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            IdentityError::ModelMismatch => {
                f.write_str("request is for a different model identity than this cache")
            }
            IdentityError::GeometryMismatch(m) => write!(f, "identity/geometry mismatch: {m}"),
            IdentityError::ReservedNamespace(n) => {
                write!(f, "raw namespace {n:#x} is reserved for interned identities")
            }
            IdentityError::Exhausted => f.write_str("namespace registry exhausted"),
            IdentityError::AlreadyInUse => {
                f.write_str("the identity must be set once, before the first sequence; build a new cache")
            }
        }
    }
}

impl std::error::Error for IdentityError {}

/// Exact interning of request identities into prefix-index namespaces (see the module docs).
///
/// Use one registry per cache: two of them give out the same namespaces for different identities. That is
/// why it cannot be cloned.
#[derive(Debug)]
pub struct NamespaceRegistry {
    model: ModelIdentity,
    map: HashMap<RequestIdentity, u64>,
    /// The identities in the order of their namespaces.
    known: Vec<RequestIdentity>,
    next: u64,
}

impl NamespaceRegistry {
    /// Creates an empty registry scoped to one model identity.
    pub fn new(model: ModelIdentity) -> Self {
        NamespaceRegistry {
            model,
            map: HashMap::new(),
            known: Vec::new(),
            next: REGISTRY_NAMESPACE_BASE,
        }
    }

    /// Model identity to which this registry is bound.
    pub fn model(&self) -> &ModelIdentity {
        &self.model
    }

    /// Number of distinct request identities seen.
    pub fn len(&self) -> usize {
        self.map.len()
    }

    /// Returns whether no request identities have been interned.
    pub fn is_empty(&self) -> bool {
        self.map.is_empty()
    }

    /// The namespace for `req`, allocating one on first use.
    pub fn namespace(&mut self, req: &RequestIdentity) -> Result<u64, IdentityError> {
        if let Some(&n) = self.map.get(req) {
            return Ok(n);
        }
        if self.next == u64::MAX {
            return Err(IdentityError::Exhausted);
        }
        let n = self.next;
        self.next += 1;
        self.map.insert(req.clone(), n);
        self.known.push(req.clone());
        Ok(n)
    }

    /// The namespace for `req` under `model`, refusing a different model identity.
    pub fn namespace_for(
        &mut self,
        model: &ModelIdentity,
        req: &RequestIdentity,
    ) -> Result<u64, IdentityError> {
        if *model != self.model {
            return Err(IdentityError::ModelMismatch);
        }
        self.namespace(req)
    }

    /// The identity that got `namespace`.
    pub fn request(&self, namespace: u64) -> Option<&RequestIdentity> {
        let i = namespace.checked_sub(REGISTRY_NAMESPACE_BASE)?;
        self.known.get(usize::try_from(i).ok()?)
    }

    /// Looks up without allocating.
    pub fn get(&self, req: &RequestIdentity) -> Option<u64> {
        self.map.get(req).copied()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    pub(crate) fn model() -> ModelIdentity {
        ModelIdentity {
            model: "stories15M".into(),
            weights_revision: "sha256:abc".into(),
            num_layers: 6,
            num_query_heads: 6,
            num_kv_heads: 6,
            head_dim: 48,
            kv_format: "f32".into(),
            position: PositionEncoding::rope(10000.0, 48),
            attention_window: None,
            tokenizer: "llama2.c-32000".into(),
        }
    }

    #[test]
    fn interning_is_exact_and_stable() {
        let mut r = NamespaceRegistry::new(model());
        let a = RequestIdentity {
            tenant: "a".into(),
            ..Default::default()
        };
        let b = RequestIdentity {
            tenant: "b".into(),
            ..Default::default()
        };
        let a_lora = RequestIdentity {
            adapter: Some("lora1".into()),
            ..a.clone()
        };
        let a_salt = RequestIdentity {
            salt: vec![1],
            ..a.clone()
        };
        let ns: Vec<u64> = [&a, &b, &a_lora, &a_salt]
            .iter()
            .map(|x| r.namespace(x).unwrap())
            .collect();
        let mut uniq = ns.clone();
        uniq.sort();
        uniq.dedup();
        assert_eq!(uniq.len(), 4);
        assert!(ns.iter().all(|&n| n >= REGISTRY_NAMESPACE_BASE));
        assert_eq!(r.namespace(&a.clone()).unwrap(), ns[0]);
        assert_eq!(r.len(), 4);
    }

    #[test]
    fn model_mismatch_is_refused() {
        let mut r = NamespaceRegistry::new(model());
        let mut other = model();
        other.weights_revision = "sha256:def".into();
        assert_eq!(
            r.namespace_for(&other, &RequestIdentity::default()),
            Err(IdentityError::ModelMismatch)
        );
        let mut rope = model();
        rope.position = PositionEncoding::rope(500000.0, 48);
        assert!(r.namespace_for(&rope, &RequestIdentity::default()).is_err());
        assert!(r.namespace_for(&model(), &RequestIdentity::default()).is_ok());
    }

    #[test]
    fn geometry_check() {
        let g = ModelGeometry {
            name: "x".into(),
            num_layers: 6,
            num_query_heads: 6,
            num_kv_heads: 6,
            head_dim: 48,
            dtype: crate::DType::F32,
        };
        assert!(model().check_geometry(&g).is_ok());
        let g2 = ModelGeometry { num_kv_heads: 2, ..g };
        assert!(model().check_geometry(&g2).is_err());
    }

    #[test]
    fn cache_shares_only_within_equal_request_identities() {
        use crate::{CacheConfig, CacheError, PagedKvCache};
        let g = ModelGeometry {
            name: "x".into(),
            num_layers: 6,
            num_query_heads: 6,
            num_kv_heads: 6,
            head_dim: 48,
            dtype: crate::DType::F32,
        };
        let cfg = CacheConfig {
            block_size: 4,
            num_blocks: 16,
            enable_prefix_caching: true,
        };
        let mut c = PagedKvCache::new_cpu(&g, cfg);
        let mut wrong = model();
        wrong.num_kv_heads = 2;
        assert!(c.set_identity(wrong).is_err(), "layout mismatch refused");
        let mut wrong = model();
        wrong.kv_format = "f16".into();
        assert!(c.set_identity(wrong).is_err(), "format mismatch refused");
        // Under a second registry, namespaces would start over and alias the first one's.
        let mut used = PagedKvCache::new_cpu(&g, cfg);
        used.create_sequence(REGISTRY_NAMESPACE_BASE, &[1]).unwrap();
        c.set_identity(model()).unwrap();
        for c in [&mut c, &mut used] {
            let in_use = CacheError::Identity(IdentityError::AlreadyInUse);
            assert_eq!(c.set_identity(model()), Err(in_use));
        }
        let prompt: Vec<u32> = (0..8).collect();
        let alice = RequestIdentity {
            tenant: "alice".into(),
            ..Default::default()
        };
        let bob = RequestIdentity {
            tenant: "bob".into(),
            ..Default::default()
        };
        let alice_lora = RequestIdentity {
            adapter: Some("l1".into()),
            ..alice.clone()
        };
        let a = c.create_sequence_as(&alice, &prompt).unwrap();
        c.mark_computed(a.seq, 8).unwrap();
        assert_eq!(c.create_sequence_as(&alice, &prompt).unwrap().cached_tokens, 8);
        assert_eq!(c.create_sequence_as(&bob, &prompt).unwrap().cached_tokens, 0);
        assert_eq!(
            c.create_sequence_as(&alice_lora, &prompt).unwrap().cached_tokens,
            0
        );
        // A raw namespace cannot reach into the interned range.
        let ns = c.identity().unwrap().get(&alice).unwrap();
        assert_eq!(
            c.create_sequence(ns, &prompt),
            Err(CacheError::Identity(IdentityError::ReservedNamespace(ns)))
        );
        assert_eq!(c.create_sequence(0, &prompt).unwrap().cached_tokens, 0);
        c.manager().check_invariants().unwrap();
    }
}
