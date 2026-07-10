//! No-op history manager.
//!
//! 1:1 port of: [`mem0-ts/oss/src/storage/DummyHistoryManager.ts`](https://github.com/mem0ai/mem0/blob/main/mem0-ts/oss/src/storage/DummyHistoryManager.ts)

use async_trait::async_trait;

use crate::storage::base::{BatchHistoryRecord, HistoryManager, HistoryRecord, StoredMessage};
use crate::utils::error::Result;

/// A history manager that discards everything. Selected when
/// `disable_history` is set (mirrors `DummyHistoryManager`).
#[derive(Debug, Default)]
pub struct DummyHistoryManager;

#[async_trait]
impl HistoryManager for DummyHistoryManager {
    async fn add_history(
        &self,
        _memory_id: &str,
        _previous_value: Option<&str>,
        _new_value: Option<&str>,
        _action: &str,
        _created_at: Option<&str>,
        _updated_at: Option<&str>,
        _is_deleted: Option<i64>,
    ) -> Result<()> {
        Ok(())
    }

    async fn get_history(&self, _memory_id: &str) -> Result<Vec<HistoryRecord>> {
        Ok(Vec::new())
    }

    async fn reset(&self) -> Result<()> {
        Ok(())
    }

    fn close(&self) {}

    async fn save_messages(&self, _messages: &[StoredMessage], _session_scope: &str) -> Result<()> {
        Ok(())
    }

    async fn get_last_messages(
        &self,
        _session_scope: &str,
        _limit: Option<u32>,
    ) -> Result<Vec<StoredMessage>> {
        Ok(Vec::new())
    }

    async fn batch_add_history(&self, _records: &[BatchHistoryRecord]) -> Result<()> {
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[tokio::test]
    async fn everything_is_a_noop() {
        let h = DummyHistoryManager;
        h.add_history("m1", None, Some("v"), "ADD", None, None, None)
            .await
            .unwrap();
        assert!(h.get_history("m1").await.unwrap().is_empty());
        h.reset().await.unwrap();
        h.close();
    }
}
