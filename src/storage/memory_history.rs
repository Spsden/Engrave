//! In-memory history manager.
//!
//! 1:1 port of: [`mem0-ts/oss/src/storage/MemoryHistoryManager.ts`](https://github.com/mem0ai/mem0/blob/main/mem0-ts/oss/src/storage/MemoryHistoryManager.ts)

use async_trait::async_trait;
use std::sync::Mutex;

use crate::storage::base::{HistoryManager, HistoryRecord};
use crate::utils::error::{Mem0Error, Result};

/// An entry kept by [`MemoryHistoryManager`] (mirrors the TS `HistoryEntry`).
#[derive(Debug, Clone)]
struct HistoryEntry {
    memory_id: String,
    previous_value: Option<String>,
    new_value: Option<String>,
    action: String,
    created_at: String,
    updated_at: Option<String>,
    is_deleted: i64,
}

/// In-memory history store (mirrors `MemoryHistoryManager`).
#[derive(Debug, Default)]
pub struct MemoryHistoryManager {
    store: Mutex<Vec<HistoryEntry>>,
}

#[async_trait]
impl HistoryManager for MemoryHistoryManager {
    async fn add_history(
        &self,
        memory_id: &str,
        previous_value: Option<&str>,
        new_value: Option<&str>,
        action: &str,
        created_at: Option<&str>,
        updated_at: Option<&str>,
        is_deleted: Option<i64>,
    ) -> Result<()> {
        let entry = HistoryEntry {
            memory_id: memory_id.to_string(),
            previous_value: previous_value.map(str::to_string),
            new_value: new_value.map(str::to_string),
            action: action.to_string(),
            created_at: created_at.map(str::to_string).unwrap_or_else(now_iso),
            updated_at: updated_at.map(str::to_string),
            is_deleted: is_deleted.unwrap_or(0),
        };
        let mut guard = self
            .store
            .lock()
            .map_err(|e| Mem0Error::History(e.to_string()))?;
        guard.push(entry);
        Ok(())
    }

    async fn get_history(&self, memory_id: &str) -> Result<Vec<HistoryRecord>> {
        let guard = self
            .store
            .lock()
            .map_err(|e| Mem0Error::History(e.to_string()))?;
        let mut matching: Vec<HistoryEntry> = guard
            .iter()
            .filter(|e| e.memory_id == memory_id)
            .cloned()
            .collect();
        // Most-recent first (mirrors the TS descending sort), capped at 100.
        matching.sort_by(|a, b| b.created_at.cmp(&a.created_at));
        matching.truncate(100);
        Ok(matching
            .into_iter()
            .map(|e| HistoryRecord {
                memory_id: e.memory_id,
                previous_value: e.previous_value,
                new_value: e.new_value,
                action: e.action,
                created_at: Some(e.created_at),
                updated_at: e.updated_at,
                is_deleted: Some(e.is_deleted),
            })
            .collect())
    }

    async fn reset(&self) -> Result<()> {
        let mut guard = self
            .store
            .lock()
            .map_err(|e| Mem0Error::History(e.to_string()))?;
        guard.clear();
        Ok(())
    }

    fn close(&self) {}
}

fn now_iso() -> String {
    chrono::Utc::now().to_rfc3339()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[tokio::test]
    async fn records_and_retrieves_history() {
        let h = MemoryHistoryManager::default();
        h.add_history("m1", None, Some("hello"), "ADD", None, None, None)
            .await
            .unwrap();
        h.add_history("m1", Some("hello"), Some("hi"), "UPDATE", None, None, None)
            .await
            .unwrap();
        let hist = h.get_history("m1").await.unwrap();
        assert_eq!(hist.len(), 2);
        // Most recent first.
        assert_eq!(hist[0].action, "UPDATE");
    }

    #[tokio::test]
    async fn reset_clears() {
        let h = MemoryHistoryManager::default();
        h.add_history("m1", None, Some("x"), "ADD", None, None, None)
            .await
            .unwrap();
        h.reset().await.unwrap();
        assert!(h.get_history("m1").await.unwrap().is_empty());
    }
}
