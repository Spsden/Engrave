//! History store trait.
//!
//! 1:1 port of: [`mem0-ts/oss/src/storage/base.ts`](https://github.com/mem0ai/mem0/blob/main/mem0-ts/oss/src/storage/base.ts)
//!
//! The V3-optional TS methods (`saveMessages`, `getLastMessages`,
//! `batchAddHistory`) are represented as defaulting trait methods that return
//! `HistoryNotSupported`; concrete implementations override them.

use async_trait::async_trait;

use crate::utils::error::{Mem0Error, Result};

/// A single history row (the TS `getHistory` return element).
#[derive(Debug, Clone, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct HistoryRecord {
    pub memory_id: String,
    pub previous_value: Option<String>,
    pub new_value: Option<String>,
    pub action: String,
    #[serde(skip_serializing_if = "Option::is_none", default)]
    pub created_at: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none", default)]
    pub updated_at: Option<String>,
    #[serde(rename = "isDeleted", skip_serializing_if = "Option::is_none", default)]
    pub is_deleted: Option<i64>,
}

/// A persisted chat message (V3 `saveMessages` / `getLastMessages` element).
#[derive(Debug, Clone, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct StoredMessage {
    pub role: String,
    pub content: String,
    #[serde(skip_serializing_if = "Option::is_none", default)]
    pub name: Option<String>,
    #[serde(rename = "createdAt", skip_serializing_if = "Option::is_none", default)]
    pub created_at: Option<String>,
}

/// Batched history insertion payload (V3 `batchAddHistory` element).
#[derive(Debug, Clone, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct BatchHistoryRecord {
    pub memory_id: String,
    pub previous_value: Option<String>,
    pub new_value: Option<String>,
    pub action: String,
    #[serde(skip_serializing_if = "Option::is_none", default)]
    pub created_at: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none", default)]
    pub updated_at: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none", default)]
    pub is_deleted: Option<i64>,
}

/// The history-store contract. SQLite / Supabase / in-memory (dummy) backends
/// implement this; `DummyHistoryManager` in the TS source becomes a no-op impl.
#[async_trait]
pub trait HistoryManager: Send + Sync {
    /// Append a history row (mirrors `addHistory`).
    async fn add_history(
        &self,
        memory_id: &str,
        previous_value: Option<&str>,
        new_value: Option<&str>,
        action: &str,
        created_at: Option<&str>,
        updated_at: Option<&str>,
        is_deleted: Option<i64>,
    ) -> Result<()>;

    /// Read the full history for a memory (mirrors `getHistory`).
    async fn get_history(&self, memory_id: &str) -> Result<Vec<HistoryRecord>>;

    /// Clear all history (mirrors `reset`).
    async fn reset(&self) -> Result<()>;

    /// Release resources (mirrors `close`).
    ///
    /// Synchronous on purpose: the TS `close()` is not awaited.
    fn close(&self);

    // ----- V3 optional methods -----------------------------------------

    /// Persist a conversation turn batch (V3 `saveMessages`).
    async fn save_messages(&self, _messages: &[StoredMessage], _session_scope: &str) -> Result<()> {
        Err(Mem0Error::History(
            "saveMessages not supported by this history store".into(),
        ))
    }

    /// Read the most recent messages for a session (V3 `getLastMessages`).
    async fn get_last_messages(
        &self,
        _session_scope: &str,
        _limit: Option<u32>,
    ) -> Result<Vec<StoredMessage>> {
        Err(Mem0Error::History(
            "getLastMessages not supported by this history store".into(),
        ))
    }

    /// Bulk-insert history rows (V3 `batchAddHistory`).
    async fn batch_add_history(&self, _records: &[BatchHistoryRecord]) -> Result<()> {
        Err(Mem0Error::History(
            "batchAddHistory not supported by this history store".into(),
        ))
    }
}
