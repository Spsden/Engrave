//! SQLite-backed local vector store.
//!
//! 1:1 provider-name port of:
//! [`mem0-ts/oss/src/vector_stores/memory.ts`](https://github.com/mem0ai/mem0/blob/main/mem0-ts/oss/src/vector_stores/memory.ts)
//!
//! In mem0-ts, the `"memory"` provider is not process-local RAM: it is a
//! `better-sqlite3` database with a `vectors` table. This Rust implementation
//! keeps that provider name and persistence behavior using `rusqlite`, so a
//! Flutter/Dart host can pass a database path while Rust remains usable on its
//! own. Vectors are stored as little-endian `f32` blobs and payloads as JSON.

use async_trait::async_trait;
use rusqlite::{params, Connection, OptionalExtension};
use serde_json::{Map, Value};
use std::sync::Mutex;
use std::time::Duration;

use super::filter::{cosine_similarity, filter_payload, tokenize};
use crate::types::{SearchFilters, VectorStoreResult};
use crate::utils::error::{Mem0Error, Result};
use crate::utils::sqlite::ensure_sqlite_directory;
use crate::vector_stores::VectorStore;

/// SQLite-backed local vector store (the mem0-ts `"memory"` provider).
pub struct MemoryVectorStore {
    conn: Mutex<Connection>,
    dimension: u32,
    db_path: String,
}

/// A row loaded from SQLite for scoring/filtering.
struct StoredVector {
    id: String,
    vector: Vec<f32>,
    payload: Map<String, Value>,
}

impl MemoryVectorStore {
    /// Construct from a [`crate::types::VectorStoreConfig`].
    ///
    /// `db_path` selects the portable SQLite file. If omitted, this matches
    /// mem0-ts and uses `~/.mem0/vector_store.db`. Pass `":memory:"` for tests
    /// or explicitly ephemeral embedders.
    pub fn new(config: &crate::types::VectorStoreConfig) -> Self {
        Self::try_new(config).expect("failed to initialize SQLite vector store")
    }

    /// Fallible constructor for callers that want an initialization error rather
    /// than the infallible factory-compatible [`MemoryVectorStore::new`].
    pub fn try_new(config: &crate::types::VectorStoreConfig) -> Result<Self> {
        let dimension = config.dimension.ok_or_else(|| {
            Mem0Error::VectorStore("`vector_store.config.dimension` is required".into())
        })?;
        let db_path = config.db_path.clone().ok_or_else(|| {
            Mem0Error::VectorStore("`vector_store.config.db_path` is required".into())
        })?;

        ensure_sqlite_directory(&db_path);
        let conn = Connection::open(if db_path.is_empty() {
            ":memory:"
        } else {
            db_path.as_str()
        })
        .map_err(|e| Mem0Error::VectorStore(e.to_string()))?;
        conn.busy_timeout(Duration::from_secs(5))
            .map_err(|e| Mem0Error::VectorStore(e.to_string()))?;

        let store = Self {
            conn: Mutex::new(conn),
            dimension,
            db_path,
        };
        store.init()?;
        Ok(store)
    }

    /// Construct with an explicit dimension and an in-RAM SQLite database.
    pub fn with_dimension(dimension: u32) -> Self {
        Self::try_new(&crate::types::VectorStoreConfig {
            dimension: Some(dimension),
            db_path: Some(":memory:".to_string()),
            ..Default::default()
        })
        .expect("in-memory SQLite vector store")
    }

    fn init(&self) -> Result<()> {
        let conn = self
            .conn
            .lock()
            .map_err(|e| Mem0Error::VectorStore(e.to_string()))?;
        conn.execute_batch(
            "PRAGMA journal_mode = WAL;
             PRAGMA synchronous = NORMAL;
             CREATE TABLE IF NOT EXISTS vectors (
                 id TEXT PRIMARY KEY,
                 vector BLOB NOT NULL,
                 payload TEXT NOT NULL,
                 user_id TEXT,
                 agent_id TEXT,
                 run_id TEXT,
                 hash TEXT,
                 data TEXT,
                 created_at TEXT,
                 updated_at TEXT
             );
             CREATE TABLE IF NOT EXISTS memory_migrations (
                 id INTEGER PRIMARY KEY AUTOINCREMENT,
                 user_id TEXT NOT NULL UNIQUE
             );
             CREATE INDEX IF NOT EXISTS idx_vectors_user_id ON vectors(user_id);
             CREATE INDEX IF NOT EXISTS idx_vectors_agent_id ON vectors(agent_id);
             CREATE INDEX IF NOT EXISTS idx_vectors_run_id ON vectors(run_id);
             CREATE INDEX IF NOT EXISTS idx_vectors_scope ON vectors(user_id, agent_id, run_id);
             CREATE INDEX IF NOT EXISTS idx_vectors_hash ON vectors(hash);",
        )
        .map_err(|e| Mem0Error::VectorStore(e.to_string()))?;
        Ok(())
    }

    /// `userId`/`agentId`/`runId` -> snake_case (mirrors mem0-ts
    /// `normalizePayload`).
    fn normalize_payload(payload: &mut Map<String, Value>) {
        for (camel, snake) in [
            ("userId", "user_id"),
            ("agentId", "agent_id"),
            ("runId", "run_id"),
        ] {
            if let Some(val) = payload.get(camel).cloned() {
                if !payload.contains_key(snake) {
                    payload.insert(snake.to_string(), val);
                }
                payload.remove(camel);
            }
        }
    }

    fn payload_text(payload: &Map<String, Value>, key: &str) -> Option<String> {
        payload
            .get(key)
            .and_then(|v| v.as_str())
            .map(str::to_string)
    }

    fn vector_to_blob(vector: &[f32]) -> Vec<u8> {
        let mut bytes = Vec::with_capacity(vector.len() * 4);
        for value in vector {
            bytes.extend_from_slice(&value.to_le_bytes());
        }
        bytes
    }

    fn blob_to_vector(blob: Vec<u8>) -> Result<Vec<f32>> {
        if blob.len() % 4 != 0 {
            return Err(Mem0Error::VectorStore(format!(
                "Corrupt vector blob length {}; expected a multiple of 4",
                blob.len()
            )));
        }

        Ok(blob
            .chunks_exact(4)
            .map(|chunk| f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]))
            .collect())
    }

    fn decode_payload(text: String) -> Result<Map<String, Value>> {
        let mut payload = match serde_json::from_str::<Value>(&text).map_err(Mem0Error::from)? {
            Value::Object(map) => map,
            _ => Map::new(),
        };
        Self::normalize_payload(&mut payload);
        Ok(payload)
    }

    fn where_clause(filters: Option<&SearchFilters>) -> (String, Vec<String>, bool) {
        let Some(filters) = filters else {
            return (String::new(), Vec::new(), false);
        };

        let mut clauses: Vec<String> = Vec::new();
        let mut values: Vec<String> = Vec::new();
        if let Some(user_id) = &filters.user_id {
            clauses.push("user_id = ?".to_string());
            values.push(user_id.clone());
        }
        if let Some(agent_id) = &filters.agent_id {
            clauses.push("agent_id = ?".to_string());
            values.push(agent_id.clone());
        }
        if let Some(run_id) = &filters.run_id {
            clauses.push("run_id = ?".to_string());
            values.push(run_id.clone());
        }

        let sql = if clauses.is_empty() {
            String::new()
        } else {
            format!(" WHERE {}", clauses.join(" AND "))
        };

        // Extra filters still need the shared Rust filter grammar. Entity keys
        // are already represented in SQL, but running the shared filter again is
        // harmless and keeps advanced logical operators exact.
        (sql, values, !filters.extra.is_empty())
    }

    fn load_vectors(
        &self,
        filters: Option<&SearchFilters>,
        include_vector: bool,
    ) -> Result<Vec<StoredVector>> {
        let conn = self
            .conn
            .lock()
            .map_err(|e| Mem0Error::VectorStore(e.to_string()))?;
        let (where_sql, values, needs_rust_filter) = Self::where_clause(filters);
        let vector_column = if include_vector { "vector" } else { "NULL" };
        let sql = format!("SELECT id, {vector_column}, payload FROM vectors{where_sql}");
        let mut stmt = conn
            .prepare(&sql)
            .map_err(|e| Mem0Error::VectorStore(e.to_string()))?;

        let params: Vec<&dyn rusqlite::ToSql> = values
            .iter()
            .map(|value| value as &dyn rusqlite::ToSql)
            .collect();
        let mut rows = stmt
            .query(params.as_slice())
            .map_err(|e| Mem0Error::VectorStore(e.to_string()))?;

        let mut out = Vec::new();
        while let Some(row) = rows
            .next()
            .map_err(|e| Mem0Error::VectorStore(e.to_string()))?
        {
            let id: String = row
                .get(0)
                .map_err(|e| Mem0Error::VectorStore(e.to_string()))?;
            let vector = if include_vector {
                let blob: Vec<u8> = row
                    .get(1)
                    .map_err(|e| Mem0Error::VectorStore(e.to_string()))?;
                Self::blob_to_vector(blob)?
            } else {
                Vec::new()
            };
            let payload_text: String = row
                .get(2)
                .map_err(|e| Mem0Error::VectorStore(e.to_string()))?;
            let payload = Self::decode_payload(payload_text)?;

            if needs_rust_filter && !filter_payload(&payload, filters) {
                continue;
            }
            out.push(StoredVector {
                id,
                vector,
                payload,
            });
        }
        Ok(out)
    }

    fn random_token(len: usize) -> String {
        use rand_compat::*;
        let chars: Vec<char> = "abcdefghijklmnopqrstuvwxyz0123456789".chars().collect();
        let mut s = String::new();
        for _ in 0..len {
            s.push(chars[rand_below(chars.len())]);
        }
        s
    }
}

#[async_trait]
impl VectorStore for MemoryVectorStore {
    async fn insert(
        &self,
        vectors: Vec<Vec<f32>>,
        ids: Vec<String>,
        payloads: Vec<Map<String, Value>>,
    ) -> Result<()> {
        let mut conn = self
            .conn
            .lock()
            .map_err(|e| Mem0Error::VectorStore(e.to_string()))?;
        let tx = conn
            .transaction()
            .map_err(|e| Mem0Error::VectorStore(e.to_string()))?;
        {
            let mut stmt = tx
                .prepare(
                    "INSERT OR REPLACE INTO vectors
                     (id, vector, payload, user_id, agent_id, run_id, hash, data, created_at, updated_at)
                     VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                )
                .map_err(|e| Mem0Error::VectorStore(e.to_string()))?;

            for ((vector, id), mut payload) in vectors.into_iter().zip(ids).zip(payloads) {
                if vector.len() as u32 != self.dimension {
                    return Err(Mem0Error::VectorStore(format!(
                        "Vector dimension mismatch. Expected {}, got {}",
                        self.dimension,
                        vector.len()
                    )));
                }
                Self::normalize_payload(&mut payload);
                let blob = Self::vector_to_blob(&vector);
                let payload_json = serde_json::to_string(&payload).map_err(Mem0Error::from)?;
                stmt.execute(params![
                    id,
                    blob,
                    payload_json,
                    Self::payload_text(&payload, "user_id"),
                    Self::payload_text(&payload, "agent_id"),
                    Self::payload_text(&payload, "run_id"),
                    Self::payload_text(&payload, "hash"),
                    Self::payload_text(&payload, "data"),
                    Self::payload_text(&payload, "createdAt"),
                    Self::payload_text(&payload, "updatedAt"),
                ])
                .map_err(|e| Mem0Error::VectorStore(e.to_string()))?;
            }
        }
        tx.commit()
            .map_err(|e| Mem0Error::VectorStore(e.to_string()))?;
        Ok(())
    }

    async fn search(
        &self,
        query: Vec<f32>,
        top_k: Option<u32>,
        filters: Option<SearchFilters>,
    ) -> Result<Vec<VectorStoreResult>> {
        if query.len() as u32 != self.dimension {
            return Err(Mem0Error::VectorStore(format!(
                "Query dimension mismatch. Expected {}, got {}",
                self.dimension,
                query.len()
            )));
        }

        let mut results: Vec<VectorStoreResult> = self
            .load_vectors(filters.as_ref(), true)?
            .into_iter()
            .map(|stored| VectorStoreResult {
                id: stored.id,
                score: Some(cosine_similarity(&query, &stored.vector)),
                payload: stored.payload,
            })
            .collect();
        results.sort_by(|a, b| {
            b.score
                .unwrap_or(0.0)
                .partial_cmp(&a.score.unwrap_or(0.0))
                .unwrap_or(std::cmp::Ordering::Equal)
        });
        results.truncate(top_k.unwrap_or(10) as usize);
        Ok(results)
    }

    async fn keyword_search(
        &self,
        query: &str,
        top_k: Option<u32>,
        filters: Option<SearchFilters>,
    ) -> Result<Option<Vec<VectorStoreResult>>> {
        let candidates: Vec<(String, Map<String, Value>, Vec<String>)> = self
            .load_vectors(filters.as_ref(), false)?
            .into_iter()
            .map(|stored| {
                let text = stored
                    .payload
                    .get("textLemmatized")
                    .and_then(|x| x.as_str())
                    .or_else(|| stored.payload.get("data").and_then(|x| x.as_str()))
                    .unwrap_or("")
                    .to_string();
                (stored.id, stored.payload, tokenize(&text))
            })
            .collect();

        if candidates.is_empty() {
            return Ok(Some(Vec::new()));
        }
        let query_tokens = tokenize(query);
        if query_tokens.is_empty() {
            return Ok(Some(Vec::new()));
        }

        let k1 = 1.5f64;
        let b = 0.75f64;
        let n = candidates.len() as f64;
        let avg_doc_length: f64 = candidates
            .iter()
            .map(|(_, _, tokens)| tokens.len() as f64)
            .sum::<f64>()
            / n;

        let mut doc_freq: std::collections::HashMap<&str, usize> = std::collections::HashMap::new();
        for term in &query_tokens {
            if doc_freq.contains_key(term.as_str()) {
                continue;
            }
            let count = candidates
                .iter()
                .filter(|(_, _, tokens)| tokens.iter().any(|t| t == term))
                .count();
            doc_freq.insert(term.as_str(), count);
        }

        let idf: std::collections::HashMap<&str, f64> = doc_freq
            .iter()
            .map(|(term, freq)| {
                (
                    *term,
                    ((n - *freq as f64 + 0.5) / (*freq as f64 + 0.5) + 1.0).ln(),
                )
            })
            .collect();

        let mut scored: Vec<VectorStoreResult> = candidates
            .iter()
            .map(|(id, payload, tokens)| {
                let doc_length = tokens.len() as f64;
                let mut score = 0.0f64;
                let mut tf: std::collections::HashMap<&str, usize> =
                    std::collections::HashMap::new();
                for token in tokens {
                    *tf.entry(token.as_str()).or_insert(0) += 1;
                }
                for term in &query_tokens {
                    let tf_val = *tf.get(term.as_str()).unwrap_or(&0) as f64;
                    if tf_val == 0.0 {
                        continue;
                    }
                    let idf_val = *idf.get(term.as_str()).unwrap_or(&0.0);
                    score += (idf_val * tf_val * (k1 + 1.0))
                        / (tf_val + k1 * (1.0 - b + (b * doc_length) / avg_doc_length));
                }
                VectorStoreResult {
                    id: id.clone(),
                    payload: payload.clone(),
                    score: Some(score),
                }
            })
            .filter(|r| r.score.unwrap_or(0.0) > 0.0)
            .collect();
        scored.sort_by(|a, b| {
            b.score
                .unwrap_or(0.0)
                .partial_cmp(&a.score.unwrap_or(0.0))
                .unwrap_or(std::cmp::Ordering::Equal)
        });
        scored.truncate(top_k.unwrap_or(10) as usize);
        Ok(Some(scored))
    }

    async fn get(&self, vector_id: &str) -> Result<Option<VectorStoreResult>> {
        let conn = self
            .conn
            .lock()
            .map_err(|e| Mem0Error::VectorStore(e.to_string()))?;
        let row = conn
            .query_row(
                "SELECT payload FROM vectors WHERE id = ?",
                [vector_id],
                |row| row.get::<_, String>(0),
            )
            .optional()
            .map_err(|e| Mem0Error::VectorStore(e.to_string()))?;
        row.map(|payload_text| {
            Ok(VectorStoreResult {
                id: vector_id.to_string(),
                payload: Self::decode_payload(payload_text)?,
                score: None,
            })
        })
        .transpose()
    }

    async fn update(
        &self,
        vector_id: &str,
        vector: Vec<f32>,
        mut payload: Map<String, Value>,
    ) -> Result<()> {
        if vector.len() as u32 != self.dimension {
            return Err(Mem0Error::VectorStore(format!(
                "Vector dimension mismatch. Expected {}, got {}",
                self.dimension,
                vector.len()
            )));
        }

        Self::normalize_payload(&mut payload);
        let blob = Self::vector_to_blob(&vector);
        let payload_json = serde_json::to_string(&payload).map_err(Mem0Error::from)?;
        let conn = self
            .conn
            .lock()
            .map_err(|e| Mem0Error::VectorStore(e.to_string()))?;
        conn.execute(
            "UPDATE vectors
             SET vector = ?, payload = ?, user_id = ?, agent_id = ?, run_id = ?,
                 hash = ?, data = ?, created_at = ?, updated_at = ?
             WHERE id = ?",
            params![
                blob,
                payload_json,
                Self::payload_text(&payload, "user_id"),
                Self::payload_text(&payload, "agent_id"),
                Self::payload_text(&payload, "run_id"),
                Self::payload_text(&payload, "hash"),
                Self::payload_text(&payload, "data"),
                Self::payload_text(&payload, "createdAt"),
                Self::payload_text(&payload, "updatedAt"),
                vector_id,
            ],
        )
        .map_err(|e| Mem0Error::VectorStore(e.to_string()))?;
        Ok(())
    }

    async fn delete(&self, vector_id: &str) -> Result<()> {
        let conn = self
            .conn
            .lock()
            .map_err(|e| Mem0Error::VectorStore(e.to_string()))?;
        conn.execute("DELETE FROM vectors WHERE id = ?", [vector_id])
            .map_err(|e| Mem0Error::VectorStore(e.to_string()))?;
        Ok(())
    }

    async fn delete_col(&self) -> Result<()> {
        let conn = self
            .conn
            .lock()
            .map_err(|e| Mem0Error::VectorStore(e.to_string()))?;
        conn.execute_batch(
            "DROP TABLE IF EXISTS vectors;
             DROP TABLE IF EXISTS memory_migrations;",
        )
        .map_err(|e| Mem0Error::VectorStore(e.to_string()))?;
        drop(conn);
        self.init()
    }

    async fn list(
        &self,
        filters: Option<SearchFilters>,
        top_k: Option<u32>,
    ) -> Result<(Vec<VectorStoreResult>, u64)> {
        let mut results: Vec<VectorStoreResult> = self
            .load_vectors(filters.as_ref(), false)?
            .into_iter()
            .map(|stored| VectorStoreResult {
                id: stored.id,
                payload: stored.payload,
                score: None,
            })
            .collect();
        let total = results.len() as u64;
        results.truncate(top_k.unwrap_or(100) as usize);
        Ok((results, total))
    }

    async fn get_user_id(&self) -> Result<String> {
        let conn = self
            .conn
            .lock()
            .map_err(|e| Mem0Error::VectorStore(e.to_string()))?;
        let existing = conn
            .query_row("SELECT user_id FROM memory_migrations LIMIT 1", [], |row| {
                row.get::<_, String>(0)
            })
            .optional()
            .map_err(|e| Mem0Error::VectorStore(e.to_string()))?;
        if let Some(id) = existing {
            return Ok(id);
        }

        let new_id = format!("{}{}", Self::random_token(13), Self::random_token(13));
        conn.execute(
            "INSERT INTO memory_migrations (user_id) VALUES (?)",
            [&new_id],
        )
        .map_err(|e| Mem0Error::VectorStore(e.to_string()))?;
        Ok(new_id)
    }

    async fn set_user_id(&self, user_id: &str) -> Result<()> {
        let conn = self
            .conn
            .lock()
            .map_err(|e| Mem0Error::VectorStore(e.to_string()))?;
        conn.execute("DELETE FROM memory_migrations", [])
            .map_err(|e| Mem0Error::VectorStore(e.to_string()))?;
        conn.execute(
            "INSERT INTO memory_migrations (user_id) VALUES (?)",
            [user_id],
        )
        .map_err(|e| Mem0Error::VectorStore(e.to_string()))?;
        Ok(())
    }

    async fn initialize(&self) -> Result<()> {
        self.init()
    }
}

// Tiny, dependency-free PRNG to avoid pulling the `rand` crate into the cdylib.
mod rand_compat {
    use std::cell::Cell;
    use std::time::{SystemTime, UNIX_EPOCH};

    thread_local! {
        static CELL_COUNTER: Cell<u64> = const { Cell::new(0xABCDEF) };
    }

    fn seed() -> u64 {
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map(|d| d.as_nanos() as u64)
            .unwrap_or(0xC0FFEE);
        let cell = CELL_COUNTER.with(|c| {
            let v = c.get();
            c.set(v.wrapping_add(1));
            v
        });
        nanos.wrapping_mul(0x9E3779B97F4A7C15).wrapping_add(cell)
    }

    thread_local! {
        static STATE: Cell<u64> = Cell::new(seed());
    }

    pub fn next_u64() -> u64 {
        STATE.with(|s| {
            let mut x = s.get();
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            s.set(x);
            x
        })
    }

    pub fn rand_below(n: usize) -> usize {
        if n == 0 {
            0
        } else {
            (next_u64() as usize) % n
        }
    }
}

impl std::fmt::Debug for MemoryVectorStore {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("MemoryVectorStore")
            .field("dimension", &self.dimension)
            .field("db_path", &self.db_path)
            .finish()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::types::VectorStoreConfig;

    fn make(dim: u32) -> MemoryVectorStore {
        MemoryVectorStore::new(&VectorStoreConfig {
            dimension: Some(dim),
            db_path: Some(":memory:".into()),
            ..Default::default()
        })
    }

    fn make_at(path: &std::path::Path, dim: u32) -> MemoryVectorStore {
        MemoryVectorStore::new(&VectorStoreConfig {
            dimension: Some(dim),
            db_path: Some(path.to_string_lossy().into_owned()),
            ..Default::default()
        })
    }

    fn payload(data: &str, user: &str) -> Map<String, Value> {
        let mut m = Map::new();
        m.insert("data".into(), Value::String(data.into()));
        m.insert("user_id".into(), Value::String(user.into()));
        m
    }

    #[tokio::test]
    async fn insert_and_search_returns_by_similarity() {
        let store = make(3);
        store
            .insert(
                vec![vec![1.0, 0.0, 0.0], vec![0.0, 1.0, 0.0]],
                vec!["a".into(), "b".into()],
                vec![payload("alpha", "u1"), payload("beta", "u1")],
            )
            .await
            .unwrap();
        let res = store.search(vec![1.0, 0.0, 0.0], None, None).await.unwrap();
        assert_eq!(res[0].id, "a");
    }

    #[tokio::test]
    async fn persists_to_db_path() {
        let tmp = tempfile::tempdir().unwrap();
        let path = tmp.path().join("vector_store.db");
        {
            let store = make_at(&path, 2);
            store
                .insert(
                    vec![vec![1.0, 0.0]],
                    vec!["a".into()],
                    vec![payload("persisted", "u1")],
                )
                .await
                .unwrap();
        }

        let reopened = make_at(&path, 2);
        let item = reopened.get("a").await.unwrap().unwrap();
        assert_eq!(
            item.payload.get("data").and_then(|v| v.as_str()),
            Some("persisted")
        );
    }

    #[tokio::test]
    async fn search_filters_by_user_id() {
        let store = make(2);
        store
            .insert(
                vec![vec![1.0, 0.0], vec![0.0, 1.0]],
                vec!["a".into(), "b".into()],
                vec![payload("x", "alice"), payload("y", "bob")],
            )
            .await
            .unwrap();
        let filters = SearchFilters {
            user_id: Some("alice".into()),
            ..Default::default()
        };
        let res = store
            .search(vec![1.0, 0.0], None, Some(filters))
            .await
            .unwrap();
        assert_eq!(res.len(), 1);
        assert_eq!(res[0].id, "a");
    }

    #[tokio::test]
    async fn keyword_search_ranks_matching_text() {
        let store = make(2);
        store
            .insert(
                vec![vec![0.0, 0.0], vec![0.0, 0.0]],
                vec!["a".into(), "b".into()],
                vec![
                    {
                        let mut p = Map::new();
                        p.insert("data".into(), Value::String("the quick brown fox".into()));
                        p
                    },
                    {
                        let mut p = Map::new();
                        p.insert("data".into(), Value::String("rust async runtime".into()));
                        p
                    },
                ],
            )
            .await
            .unwrap();
        let res = store
            .keyword_search("brown fox", Some(10), None)
            .await
            .unwrap()
            .unwrap();
        assert_eq!(res.len(), 1);
        assert_eq!(res[0].id, "a");
    }

    #[tokio::test]
    async fn dimension_mismatch_is_rejected() {
        let store = make(3);
        let err = store
            .insert(vec![vec![1.0, 0.0]], vec!["a".into()], vec![Map::new()])
            .await
            .unwrap_err();
        assert!(err.to_string().contains("dimension mismatch"));
    }

    #[tokio::test]
    async fn get_update_delete_work() {
        let store = make(2);
        store
            .insert(
                vec![vec![1.0, 0.0]],
                vec!["a".into()],
                vec![payload("x", "u")],
            )
            .await
            .unwrap();
        assert!(store.get("a").await.unwrap().is_some());
        store
            .update("a", vec![0.0, 1.0], payload("y", "u"))
            .await
            .unwrap();
        store.delete("a").await.unwrap();
        assert!(store.get("a").await.unwrap().is_none());
    }

    #[tokio::test]
    async fn or_filter_matches_any() {
        let store = make(2);
        store
            .insert(
                vec![vec![1.0, 0.0], vec![0.0, 1.0]],
                vec!["a".into(), "b".into()],
                vec![payload("x", "alice"), payload("y", "bob")],
            )
            .await
            .unwrap();
        let mut filters = SearchFilters::default();
        filters.extra.insert(
            "OR".into(),
            Value::Array(vec![
                serde_json::json!({ "user_id": "alice" }),
                serde_json::json!({ "user_id": "bob" }),
            ]),
        );
        let res = store
            .search(vec![1.0, 0.0], None, Some(filters))
            .await
            .unwrap();
        assert_eq!(res.len(), 2);
    }

    #[tokio::test]
    async fn wildcard_matches_any_value() {
        let store = make(2);
        store
            .insert(
                vec![vec![1.0, 0.0]],
                vec!["a".into()],
                vec![{
                    let mut m = Map::new();
                    m.insert("topic".into(), Value::String("rust".into()));
                    m
                }],
            )
            .await
            .unwrap();
        let mut filters = SearchFilters::default();
        filters
            .extra
            .insert("topic".into(), Value::String("*".into()));
        let res = store
            .search(vec![1.0, 0.0], None, Some(filters))
            .await
            .unwrap();
        assert_eq!(res.len(), 1);
    }

    #[tokio::test]
    async fn user_id_round_trips_through_sqlite() {
        let tmp = tempfile::tempdir().unwrap();
        let path = tmp.path().join("vector_store.db");
        let store = make_at(&path, 2);
        store.set_user_id("device-user").await.unwrap();
        drop(store);

        let reopened = make_at(&path, 2);
        assert_eq!(reopened.get_user_id().await.unwrap(), "device-user");
    }
}
