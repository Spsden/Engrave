//! Error types for the mem0 Rust port.
//!
//! Maps to: _no direct TS counterpart_ — TypeScript throws generic `Error`
//! instances at runtime. Rust models the same failure modes as a closed
//! [`Mem0Error`] enum so callers can `match` on the exact cause, and the FFI
//! surface can translate each variant into a deterministic Dart/`Result` code.

use thiserror::Error;

/// The single error type returned by every fallible mem0 operation.
///
/// Variants are intentionally granular so that `flutter_rust_bridge` can map
/// them to typed Dart exceptions without losing information.
#[derive(Debug, Error)]
pub enum Mem0Error {
    /// Configuration failed validation or merging (mirrors `zod` parse failures
    /// and the explicit `throw new Error(...)` calls in `config/manager.ts`).
    #[error("config error: {0}")]
    Config(String),

    /// An embedding provider returned an error or produced an unexpected
    /// payload (mirrors failures surfaced from `embeddings/*.ts`).
    #[error("embedding error: {0}")]
    Embedding(String),

    /// A vector-store operation failed (mirrors failures surfaced from
    /// `vector_stores/*.ts`).
    #[error("vector store error: {0}")]
    VectorStore(String),

    /// An LLM provider call failed (mirrors failures surfaced from `llms/*.ts`).
    #[error("llm error: {0}")]
    Llm(String),

    /// A history-store operation failed (mirrors failures surfaced from
    /// `storage/*.ts`).
    #[error("history store error: {0}")]
    History(String),

    /// JSON (de)serialization failed. Equivalent to a thrown `SyntaxError` or a
    /// failed `JSON.parse` in the TS extraction pipeline.
    #[error("serialization error: {0}")]
    Serde(#[from] serde_json::Error),

    /// An underlying HTTP request failed (`reqwest` transport / status error).
    #[error("http error: {0}")]
    Http(#[from] reqwest::Error),

    /// An entity identifier was empty, whitespace-only, or contained internal
    /// whitespace. Mirrors `validateAndTrimEntityId` in `memory/index.ts`.
    #[error("invalid entity id ({name}): {reason}")]
    InvalidEntityId { name: String, reason: String },

    /// A search parameter (`threshold` / `topK`) was out of range. Mirrors
    /// `validateSearchParams` in `memory/index.ts`.
    #[error("invalid search params: {0}")]
    InvalidSearchParams(String),

    /// Top-level entity params (`user_id` etc.) were passed where a `filters`
    /// map is required. Mirrors `rejectTopLevelEntityParams`.
    #[error("{0}")]
    InvalidArguments(String),

    /// Initialization (embedding-dimension auto-detection / vector-store boot)
    /// failed. Mirrors the `_initError` path in the `Memory` constructor.
    #[error("initialization failed: {0}")]
    Initialization(String),

    /// Catch-all for errors forwarded from a downstream provider-specific
    /// library that does not fit the categories above.
    #[error("{0}")]
    Other(String),
}

/// Convenience alias used throughout the crate so signatures read as
/// `Result<T, Mem0Error>` rather than the fully-qualified path.
pub type Result<T> = std::result::Result<T, Mem0Error>;

impl Mem0Error {
    /// Build a [`Mem0Error::Config`] from anything stringifiable — keeps
    /// `ConfigManager` call-sites terse.
    #[inline]
    pub fn config(msg: impl Into<String>) -> Self {
        Self::Config(msg.into())
    }

    /// Build a [`Mem0Error::InvalidArguments`] from anything stringifiable.
    #[inline]
    pub fn invalid_args(msg: impl Into<String>) -> Self {
        Self::InvalidArguments(msg.into())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn display_messages_are_human_readable() {
        assert_eq!(
            Mem0Error::Config("missing llm provider".into()).to_string(),
            "config error: missing llm provider"
        );
        assert_eq!(
            Mem0Error::InvalidEntityId {
                name: "user_id".into(),
                reason: "cannot be empty".into(),
            }
            .to_string(),
            "invalid entity id (user_id): cannot be empty"
        );
    }

    #[test]
    fn serde_error_converts_via_from() {
        let err: Mem0Error = serde_json::from_str::<serde_json::Value>("{bad}")
            .unwrap_err()
            .into();
        assert!(matches!(err, Mem0Error::Serde(_)));
    }

    #[test]
    fn helpers_build_expected_variants() {
        assert!(matches!(Mem0Error::config("x"), Mem0Error::Config(_)));
        assert!(matches!(
            Mem0Error::invalid_args("y"),
            Mem0Error::InvalidArguments(_)
        ));
    }
}
