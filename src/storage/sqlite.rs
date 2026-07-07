//! SQLite-backed history manager.
//!
//! 1:1 port of: [`mem0-ts/oss/src/storage/SQLiteManager.ts`](https://github.com/mem0ai/mem0/blob/main/mem0-ts/oss/src/storage/SQLiteManager.ts)
//!
//! Uses `rusqlite` with the `bundled` feature so SQLite is compiled into the
//! crate (no system dependency; works on iOS). A path of `":memory:"` keeps the
//! database in RAM — handy for tests and ephemeral embedding.

use async_trait::async_trait;
use rusqlite::Connection;
use std::sync::Mutex;

use crate::storage::base::{BatchHistoryRecord, HistoryManager, HistoryRecord, StoredMessage};
use crate::utils::error::{Mem0Error, Result};
use crate::utils::sqlite::ensure_sqlite_directory;

/// SQLite history store (mirrors `SQLiteManager`).
pub struct SqliteManager {
    conn: Mutex<Connection>,
}

impl std::fmt::Debug for SqliteManager {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("SqliteManager").finish()
    }
}

impl SqliteManager {
    /// Open (or create) the database at `db_path`. `":memory:"` is in-RAM.
    pub fn new(db_path: &str) -> Result<Self> {
        ensure_sqlite_directory(db_path);
        let conn = Connection::open(if db_path.is_empty() {
            ":memory:"
        } else {
            db_path
        })
        .map_err(|e| Mem0Error::History(e.to_string()))?;
        let me = Self {
            conn: Mutex::new(conn),
        };
        me.init()?;
        Ok(me)
    }

    /// Open an in-RAM database (test convenience).
    pub fn in_memory() -> Result<Self> {
        Self::new(":memory:")
    }

    fn init(&self) -> Result<()> {
        let conn = self
            .conn
            .lock()
            .map_err(|e| Mem0Error::History(e.to_string()))?;
        conn.execute_batch(
            "CREATE TABLE IF NOT EXISTS memory_history (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                memory_id TEXT NOT NULL,
                previous_value TEXT,
                new_value TEXT,
                action TEXT NOT NULL,
                created_at TEXT,
                updated_at TEXT,
                is_deleted INTEGER DEFAULT 0
            );
            CREATE TABLE IF NOT EXISTS messages (
                id TEXT PRIMARY KEY,
                session_scope TEXT,
                role TEXT,
                content TEXT,
                name TEXT,
                created_at TEXT
            );",
        )
        .map_err(|e| Mem0Error::History(e.to_string()))?;
        Ok(())
    }
}

#[async_trait]
impl HistoryManager for SqliteManager {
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
        let conn = self
            .conn
            .lock()
            .map_err(|e| Mem0Error::History(e.to_string()))?;
        conn.execute(
            "INSERT INTO memory_history
             (memory_id, previous_value, new_value, action, created_at, updated_at, is_deleted)
             VALUES (?, ?, ?, ?, ?, ?, ?)",
            rusqlite::params![
                memory_id,
                previous_value,
                new_value,
                action,
                created_at,
                updated_at,
                is_deleted.unwrap_or(0),
            ],
        )
        .map_err(|e| Mem0Error::History(e.to_string()))?;
        Ok(())
    }

    async fn get_history(&self, memory_id: &str) -> Result<Vec<HistoryRecord>> {
        let conn = self
            .conn
            .lock()
            .map_err(|e| Mem0Error::History(e.to_string()))?;
        let mut stmt = conn
            .prepare(
                "SELECT memory_id, previous_value, new_value, action, created_at, updated_at, is_deleted
                 FROM memory_history WHERE memory_id = ? ORDER BY id DESC",
            )
            .map_err(|e| Mem0Error::History(e.to_string()))?;
        let rows: Vec<HistoryRecord> = stmt
            .query_map([memory_id], |row| {
                Ok(HistoryRecord {
                    memory_id: row.get::<_, String>(0)?,
                    previous_value: row.get::<_, Option<String>>(1)?,
                    new_value: row.get::<_, Option<String>>(2)?,
                    action: row.get::<_, String>(3)?,
                    created_at: row.get::<_, Option<String>>(4)?,
                    updated_at: row.get::<_, Option<String>>(5)?,
                    is_deleted: row.get::<_, Option<i64>>(6)?,
                })
            })
            .map_err(|e| Mem0Error::History(e.to_string()))?
            .collect::<rusqlite::Result<_>>()
            .map_err(|e| Mem0Error::History(e.to_string()))?;
        Ok(rows)
    }

    async fn save_messages(&self, messages: &[StoredMessage], session_scope: &str) -> Result<()> {
        if messages.is_empty() {
            return Ok(());
        }
        let conn = self
            .conn
            .lock()
            .map_err(|e| Mem0Error::History(e.to_string()))?;
        let now = chrono::Utc::now().to_rfc3339();
        // Insert all, then evict all but the 10 newest for this session.
        let tx = conn
            .unchecked_transaction()
            .map_err(|e| Mem0Error::History(e.to_string()))?;
        for msg in messages {
            tx.execute(
                "INSERT INTO messages (id, session_scope, role, content, name, created_at)
                 VALUES (?, ?, ?, ?, ?, ?)",
                rusqlite::params![
                    uuid::Uuid::new_v4().to_string(),
                    session_scope,
                    msg.role,
                    msg.content,
                    msg.name,
                    now,
                ],
            )
            .map_err(|e| Mem0Error::History(e.to_string()))?;
        }
        tx.execute_batch(
            "DELETE FROM messages WHERE session_scope = ? AND id NOT IN (
                SELECT id FROM (
                    SELECT id FROM messages WHERE session_scope = ? ORDER BY created_at DESC LIMIT 10
                )
            );",
        )
        .map_err(|e| Mem0Error::History(e.to_string()))?;
        tx.commit().map_err(|e| Mem0Error::History(e.to_string()))?;
        Ok(())
    }

    async fn get_last_messages(
        &self,
        session_scope: &str,
        limit: Option<u32>,
    ) -> Result<Vec<StoredMessage>> {
        let limit = limit.unwrap_or(10);
        let conn = self
            .conn
            .lock()
            .map_err(|e| Mem0Error::History(e.to_string()))?;
        let mut stmt = conn
            .prepare(
                "SELECT role, content, name, created_at FROM (
                    SELECT role, content, name, created_at FROM messages
                    WHERE session_scope = ? ORDER BY created_at DESC LIMIT ?
                 ) ORDER BY created_at ASC",
            )
            .map_err(|e| Mem0Error::History(e.to_string()))?;
        let rows = stmt
            .query_map(rusqlite::params![session_scope, limit], |row| {
                Ok(StoredMessage {
                    role: row.get::<_, String>(0)?,
                    content: row.get::<_, String>(1)?,
                    name: row.get::<_, Option<String>>(2)?,
                    created_at: row.get::<_, Option<String>>(3)?,
                })
            })
            .map_err(|e| Mem0Error::History(e.to_string()))?
            .collect::<rusqlite::Result<_>>()
            .map_err(|e| Mem0Error::History(e.to_string()))?;
        Ok(rows)
    }

    async fn batch_add_history(&self, records: &[BatchHistoryRecord]) -> Result<()> {
        let conn = self
            .conn
            .lock()
            .map_err(|e| Mem0Error::History(e.to_string()))?;
        let tx = conn
            .unchecked_transaction()
            .map_err(|e| Mem0Error::History(e.to_string()))?;
        for r in records {
            tx.execute(
                "INSERT INTO memory_history
                 (memory_id, previous_value, new_value, action, created_at, updated_at, is_deleted)
                 VALUES (?, ?, ?, ?, ?, ?, ?)",
                rusqlite::params![
                    r.memory_id,
                    r.previous_value,
                    r.new_value,
                    r.action,
                    r.created_at,
                    r.updated_at,
                    r.is_deleted.unwrap_or(0),
                ],
            )
            .map_err(|e| Mem0Error::History(e.to_string()))?;
        }
        tx.commit().map_err(|e| Mem0Error::History(e.to_string()))?;
        Ok(())
    }

    async fn reset(&self) -> Result<()> {
        let conn = self
            .conn
            .lock()
            .map_err(|e| Mem0Error::History(e.to_string()))?;
        conn.execute_batch("DROP TABLE IF EXISTS memory_history; DROP TABLE IF EXISTS messages;")
            .map_err(|e| Mem0Error::History(e.to_string()))?;
        drop(conn);
        self.init()?;
        Ok(())
    }

    fn close(&self) {
        // The connection is dropped when the manager is dropped.
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[tokio::test]
    async fn add_and_get_history() {
        let h = SqliteManager::in_memory().unwrap();
        h.add_history("m1", None, Some("v1"), "ADD", None, None, None)
            .await
            .unwrap();
        h.add_history("m1", Some("v1"), Some("v2"), "UPDATE", None, None, None)
            .await
            .unwrap();
        let hist = h.get_history("m1").await.unwrap();
        assert_eq!(hist.len(), 2);
        assert_eq!(hist[0].action, "UPDATE"); // newest first
    }

    #[tokio::test]
    async fn batch_insert_works() {
        let h = SqliteManager::in_memory().unwrap();
        let records = vec![
            BatchHistoryRecord {
                memory_id: "m1".into(),
                previous_value: None,
                new_value: Some("a".into()),
                action: "ADD".into(),
                created_at: None,
                updated_at: None,
                is_deleted: None,
            },
            BatchHistoryRecord {
                memory_id: "m1".into(),
                previous_value: Some("a".into()),
                new_value: Some("b".into()),
                action: "UPDATE".into(),
                created_at: None,
                updated_at: None,
                is_deleted: None,
            },
        ];
        h.batch_add_history(&records).await.unwrap();
        assert_eq!(h.get_history("m1").await.unwrap().len(), 2);
    }

    #[tokio::test]
    async fn save_and_get_last_messages() {
        let h = SqliteManager::in_memory().unwrap();
        let msgs = vec![
            StoredMessage {
                role: "user".into(),
                content: "hello".into(),
                name: None,
                created_at: None,
            },
            StoredMessage {
                role: "assistant".into(),
                content: "hi".into(),
                name: None,
                created_at: None,
            },
        ];
        h.save_messages(&msgs, "session-1").await.unwrap();
        let last = h.get_last_messages("session-1", None).await.unwrap();
        assert_eq!(last.len(), 2);
        // Ascending order after the inner DESC/LIMIT.
        assert_eq!(last[0].content, "hello");
    }

    #[tokio::test]
    async fn reset_clears_tables() {
        let h = SqliteManager::in_memory().unwrap();
        h.add_history("m1", None, Some("x"), "ADD", None, None, None)
            .await
            .unwrap();
        h.reset().await.unwrap();
        assert!(h.get_history("m1").await.unwrap().is_empty());
    }
}
