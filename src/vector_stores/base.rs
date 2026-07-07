//! Vector store trait.
//!
//! 1:1 port of: [`mem0-ts/oss/src/vector_stores/base.ts`](https://github.com/mem0ai/mem0/blob/main/mem0-ts/oss/src/vector_stores/base.ts)
//!
//! The optional `keywordSearch` method in the TS interface is represented here
//! as a defaulting trait method that returns `None` ("not supported") — concrete
//! stores that implement BM25 override it.

use async_trait::async_trait;

use crate::types::{SearchFilters, VectorStoreResult};
use crate::utils::error::Result;

/// The storage contract every backend (`memory`, `qdrant`, `pgvector`, ...)
/// implements. `Send + Sync` so a `Memory` instance can live behind an
/// `Arc<dyn VectorStore>` and be shared across async tasks.
#[async_trait]
pub trait VectorStore: Send + Sync {
    /// Insert a batch of vectors with ids and payloads.
    ///
    /// Mirrors `insert(vectors, ids, payloads)`.
    async fn insert(
        &self,
        vectors: Vec<Vec<f32>>,
        ids: Vec<String>,
        payloads: Vec<serde_json::Map<String, serde_json::Value>>,
    ) -> Result<()>;

    /// Nearest-neighbour search.
    ///
    /// Mirrors `search(query, topK?, filters?)`.
    async fn search(
        &self,
        query: Vec<f32>,
        top_k: Option<u32>,
        filters: Option<SearchFilters>,
    ) -> Result<Vec<VectorStoreResult>>;

    /// Optional BM25 / keyword search. Returns `None` when unsupported by the
    /// backend, mirroring the TS optional method.
    async fn keyword_search(
        &self,
        _query: &str,
        _top_k: Option<u32>,
        _filters: Option<SearchFilters>,
    ) -> Result<Option<Vec<VectorStoreResult>>> {
        Ok(None)
    }

    /// Fetch a single record by id (mirrors `get(vectorId)`).
    async fn get(&self, vector_id: &str) -> Result<Option<VectorStoreResult>>;

    /// Overwrite a record's vector + payload (mirrors `update`).
    async fn update(
        &self,
        vector_id: &str,
        vector: Vec<f32>,
        payload: serde_json::Map<String, serde_json::Value>,
    ) -> Result<()>;

    /// Delete a single record (mirrors `delete(vectorId)`).
    async fn delete(&self, vector_id: &str) -> Result<()>;

    /// Drop the entire collection (mirrors `deleteCol()`).
    async fn delete_col(&self) -> Result<()>;

    /// List matching records with a total count (mirrors `list(...)`).
    async fn list(
        &self,
        filters: Option<SearchFilters>,
        top_k: Option<u32>,
    ) -> Result<(Vec<VectorStoreResult>, u64)>;

    /// Current user-id scope (mirrors `getUserId()`).
    async fn get_user_id(&self) -> Result<String>;

    /// Set the user-id scope (mirrors `setUserId(userId)`).
    async fn set_user_id(&self, user_id: &str) -> Result<()>;

    /// Create the backing collection/table if needed (mirrors `initialize()`).
    async fn initialize(&self) -> Result<()>;
}
