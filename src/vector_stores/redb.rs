//! Persistent vector store backed by [`redb`].
//!
//! Pure-Rust embedded on-disk store (no C dependency) — the persistence option
//! for the embeddable build. The API mirrors [`super::MemoryVectorStore`]; the
//! filter grammar, cosine search and inline BM25 keyword search are shared via
//! [`super::filter`]. Records are serialized as `{ vector, payload }` JSON.

#![cfg(feature = "persistent")]

use async_trait::async_trait;
use redb::{Database, ReadableTable, TableDefinition};
use serde::{Deserialize, Serialize};
use serde_json::{Map, Value};
use std::path::PathBuf;
use std::sync::Mutex;

use super::filter::{cosine_similarity, filter_payload, tokenize};
use crate::types::{SearchFilters, VectorStoreResult};
use crate::utils::error::{Mem0Error, Result};
use crate::utils::sqlite::get_default_vector_store_db_path;
use crate::vector_stores::VectorStore;

const VECTORS_TABLE: TableDefinition<&str, &[u8]> = TableDefinition::new("vectors");
const META_TABLE: TableDefinition<&str, &str> = TableDefinition::new("meta");

/// Persistent vector store (the `redb` provider).
pub struct RedbVectorStore {
    db: Mutex<Database>,
    file: PathBuf,
    dimension: u32,
}

/// On-disk record shape.
#[derive(Serialize, Deserialize)]
struct StoredRecord {
    vector: Vec<f32>,
    payload: Map<String, Value>,
}

impl RedbVectorStore {
    /// Construct from a [`crate::types::VectorStoreConfig`].
    ///
    /// `dbPath` selects the file; `":memory:"` or `None` uses a temp file so the
    /// store still works without a writable home directory (tests / sandboxed
    /// apps). `dimension` defaults to 1536 when unset.
    pub fn new(config: &crate::types::VectorStoreConfig) -> Result<Self> {
        let dimension = config.dimension.unwrap_or(1536);
        let file = match config.db_path.as_deref() {
            Some(p) if !p.is_empty() && p != ":memory:" => PathBuf::from(p),
            _ => {
                let p = get_default_vector_store_db_path();
                if p.as_os_str().is_empty() {
                    tempfile::tempdir()
                        .map_err(|e| Mem0Error::VectorStore(e.to_string()))?
                        .keep()
                        .join("vector_store.redb")
                } else {
                    p.with_extension("redb")
                }
            }
        };
        if let Some(parent) = file.parent() {
            if !parent.as_os_str().is_empty() {
                let _ = std::fs::create_dir_all(parent);
            }
        }
        let db = Database::create(&file).map_err(|e| Mem0Error::VectorStore(e.to_string()))?;
        let me = Self {
            db: Mutex::new(db),
            file: file.clone(),
            dimension,
        };
        me.ensure_tables()?;
        me.persist_meta("dimension", &dimension.to_string())?;
        Ok(me)
    }

    fn ensure_tables(&self) -> Result<()> {
        let db = self
            .db
            .lock()
            .map_err(|e| Mem0Error::VectorStore(e.to_string()))?;
        let txn = db
            .begin_write()
            .map_err(|e| Mem0Error::VectorStore(e.to_string()))?;
        let _ = txn
            .open_table(VECTORS_TABLE)
            .map_err(|e| Mem0Error::VectorStore(e.to_string()))?;
        let _ = txn
            .open_table(META_TABLE)
            .map_err(|e| Mem0Error::VectorStore(e.to_string()))?;
        txn.commit()
            .map_err(|e| Mem0Error::VectorStore(e.to_string()))?;
        Ok(())
    }

    fn persist_meta(&self, key: &str, value: &str) -> Result<()> {
        let db = self
            .db
            .lock()
            .map_err(|e| Mem0Error::VectorStore(e.to_string()))?;
        let txn = db
            .begin_write()
            .map_err(|e| Mem0Error::VectorStore(e.to_string()))?;
        {
            let mut t = txn
                .open_table(META_TABLE)
                .map_err(|e| Mem0Error::VectorStore(e.to_string()))?;
            t.insert(key, value)
                .map_err(|e| Mem0Error::VectorStore(e.to_string()))?;
        }
        txn.commit()
            .map_err(|e| Mem0Error::VectorStore(e.to_string()))?;
        Ok(())
    }

    fn read_all(&self) -> Result<Vec<(String, StoredRecord)>> {
        let db = self
            .db
            .lock()
            .map_err(|e| Mem0Error::VectorStore(e.to_string()))?;
        let txn = db
            .begin_read()
            .map_err(|e| Mem0Error::VectorStore(e.to_string()))?;
        let table = txn
            .open_table(VECTORS_TABLE)
            .map_err(|e| Mem0Error::VectorStore(e.to_string()))?;
        let mut out = Vec::new();
        for item in table
            .iter()
            .map_err(|e| Mem0Error::VectorStore(e.to_string()))?
        {
            let (k, v) = item.map_err(|e| Mem0Error::VectorStore(e.to_string()))?;
            let id = k.value().to_string();
            let bytes = v.value();
            let record: StoredRecord =
                serde_json::from_slice(bytes).map_err(|e| Mem0Error::VectorStore(e.to_string()))?;
            out.push((id, record));
        }
        Ok(out)
    }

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
}

impl std::fmt::Debug for RedbVectorStore {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("RedbVectorStore")
            .field("file", &self.file)
            .field("dimension", &self.dimension)
            .finish()
    }
}

#[async_trait]
impl VectorStore for RedbVectorStore {
    async fn insert(
        &self,
        vectors: Vec<Vec<f32>>,
        ids: Vec<String>,
        payloads: Vec<Map<String, Value>>,
    ) -> Result<()> {
        let db = self
            .db
            .lock()
            .map_err(|e| Mem0Error::VectorStore(e.to_string()))?;
        let txn = db
            .begin_write()
            .map_err(|e| Mem0Error::VectorStore(e.to_string()))?;
        {
            let mut t = txn
                .open_table(VECTORS_TABLE)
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
                let record = StoredRecord { vector, payload };
                let bytes = serde_json::to_vec(&record).map_err(Mem0Error::from)?;
                t.insert(id.as_str(), bytes.as_slice())
                    .map_err(|e| Mem0Error::VectorStore(e.to_string()))?;
            }
        }
        txn.commit()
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
        let records = self.read_all()?;
        let top_k = top_k.unwrap_or(10) as usize;
        let mut results: Vec<VectorStoreResult> = records
            .into_iter()
            .filter(|(_, r)| filter_payload(&r.payload, filters.as_ref()))
            .map(|(id, r)| {
                let score = cosine_similarity(&query, &r.vector);
                VectorStoreResult {
                    id,
                    payload: r.payload,
                    score: Some(score),
                }
            })
            .collect();
        results.sort_by(|a, b| {
            b.score
                .unwrap_or(0.0)
                .partial_cmp(&a.score.unwrap_or(0.0))
                .unwrap_or(std::cmp::Ordering::Equal)
        });
        results.truncate(top_k);
        Ok(results)
    }

    async fn keyword_search(
        &self,
        query: &str,
        top_k: Option<u32>,
        filters: Option<SearchFilters>,
    ) -> Result<Option<Vec<VectorStoreResult>>> {
        let records = self.read_all()?;
        let top_k = top_k.unwrap_or(10) as usize;

        let candidates: Vec<(String, Map<String, Value>, Vec<String>)> = records
            .into_iter()
            .filter(|(_, r)| filter_payload(&r.payload, filters.as_ref()))
            .map(|(id, r)| {
                let text = r
                    .payload
                    .get("textLemmatized")
                    .and_then(|x| x.as_str())
                    .or_else(|| r.payload.get("data").and_then(|x| x.as_str()))
                    .unwrap_or("")
                    .to_string();
                (id, r.payload, tokenize(&text))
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
            .map(|(_, _, t)| t.len() as f64)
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
                for t in tokens {
                    *tf.entry(t.as_str()).or_insert(0) += 1;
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
        scored.truncate(top_k);
        Ok(Some(scored))
    }

    async fn get(&self, vector_id: &str) -> Result<Option<VectorStoreResult>> {
        let db = self
            .db
            .lock()
            .map_err(|e| Mem0Error::VectorStore(e.to_string()))?;
        let txn = db
            .begin_read()
            .map_err(|e| Mem0Error::VectorStore(e.to_string()))?;
        let table = txn
            .open_table(VECTORS_TABLE)
            .map_err(|e| Mem0Error::VectorStore(e.to_string()))?;
        match table
            .get(vector_id)
            .map_err(|e| Mem0Error::VectorStore(e.to_string()))?
        {
            Some(v) => {
                let record: StoredRecord = serde_json::from_slice(v.value())
                    .map_err(|e| Mem0Error::VectorStore(e.to_string()))?;
                Ok(Some(VectorStoreResult {
                    id: vector_id.to_string(),
                    payload: record.payload,
                    score: None,
                }))
            }
            None => Ok(None),
        }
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
        let record = StoredRecord { vector, payload };
        let bytes = serde_json::to_vec(&record).map_err(Mem0Error::from)?;
        let db = self
            .db
            .lock()
            .map_err(|e| Mem0Error::VectorStore(e.to_string()))?;
        let txn = db
            .begin_write()
            .map_err(|e| Mem0Error::VectorStore(e.to_string()))?;
        {
            let mut t = txn
                .open_table(VECTORS_TABLE)
                .map_err(|e| Mem0Error::VectorStore(e.to_string()))?;
            t.insert(vector_id, bytes.as_slice())
                .map_err(|e| Mem0Error::VectorStore(e.to_string()))?;
        }
        txn.commit()
            .map_err(|e| Mem0Error::VectorStore(e.to_string()))?;
        Ok(())
    }

    async fn delete(&self, vector_id: &str) -> Result<()> {
        let db = self
            .db
            .lock()
            .map_err(|e| Mem0Error::VectorStore(e.to_string()))?;
        let txn = db
            .begin_write()
            .map_err(|e| Mem0Error::VectorStore(e.to_string()))?;
        {
            let mut t = txn
                .open_table(VECTORS_TABLE)
                .map_err(|e| Mem0Error::VectorStore(e.to_string()))?;
            t.remove(vector_id)
                .map_err(|e| Mem0Error::VectorStore(e.to_string()))?;
        }
        txn.commit()
            .map_err(|e| Mem0Error::VectorStore(e.to_string()))?;
        Ok(())
    }

    async fn delete_col(&self) -> Result<()> {
        let db = self
            .db
            .lock()
            .map_err(|e| Mem0Error::VectorStore(e.to_string()))?;
        let txn = db
            .begin_write()
            .map_err(|e| Mem0Error::VectorStore(e.to_string()))?;
        txn.delete_table(VECTORS_TABLE)
            .map_err(|e| Mem0Error::VectorStore(e.to_string()))?;
        txn.commit()
            .map_err(|e| Mem0Error::VectorStore(e.to_string()))?;
        self.ensure_tables()?;
        Ok(())
    }

    async fn list(
        &self,
        filters: Option<SearchFilters>,
        top_k: Option<u32>,
    ) -> Result<(Vec<VectorStoreResult>, u64)> {
        let records = self.read_all()?;
        let top_k = top_k.unwrap_or(100) as usize;
        let results: Vec<VectorStoreResult> = records
            .into_iter()
            .filter(|(_, r)| filter_payload(&r.payload, filters.as_ref()))
            .map(|(id, r)| VectorStoreResult {
                id,
                payload: r.payload,
                score: None,
            })
            .collect();
        let total = results.len() as u64;
        Ok((results.into_iter().take(top_k).collect(), total))
    }

    async fn get_user_id(&self) -> Result<String> {
        let db = self
            .db
            .lock()
            .map_err(|e| Mem0Error::VectorStore(e.to_string()))?;
        let txn = db
            .begin_read()
            .map_err(|e| Mem0Error::VectorStore(e.to_string()))?;
        let table = txn
            .open_table(META_TABLE)
            .map_err(|e| Mem0Error::VectorStore(e.to_string()))?;
        if let Some(v) = table
            .get("user_id")
            .map_err(|e| Mem0Error::VectorStore(e.to_string()))?
        {
            return Ok(v.value().to_string());
        }
        drop(db);
        let new_id = format!("redb-{}", uuid::Uuid::new_v4());
        self.persist_meta("user_id", &new_id)?;
        Ok(new_id)
    }

    async fn set_user_id(&self, user_id: &str) -> Result<()> {
        self.persist_meta("user_id", user_id)
    }

    async fn initialize(&self) -> Result<()> {
        self.ensure_tables()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::types::VectorStoreConfig;

    fn tmp_store(dimension: u32) -> RedbVectorStore {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.keep().join("v.redb");
        RedbVectorStore::new(&VectorStoreConfig {
            dimension: Some(dimension),
            db_path: Some(path.to_string_lossy().into_owned()),
            ..Default::default()
        })
        .unwrap()
    }

    #[tokio::test]
    async fn insert_search_get_update_delete() {
        let store = tmp_store(3);
        let mut p = Map::new();
        p.insert("data".into(), Value::String("alpha".into()));
        p.insert("user_id".into(), Value::String("u1".into()));
        store
            .insert(vec![vec![1.0, 0.0, 0.0]], vec!["a".into()], vec![p])
            .await
            .unwrap();

        let res = store.search(vec![1.0, 0.0, 0.0], None, None).await.unwrap();
        assert_eq!(res[0].id, "a");

        assert!(store.get("a").await.unwrap().is_some());

        let mut np = Map::new();
        np.insert("data".into(), Value::String("beta".into()));
        store.update("a", vec![0.0, 1.0, 0.0], np).await.unwrap();

        store.delete("a").await.unwrap();
        assert!(store.get("a").await.unwrap().is_none());
    }

    #[tokio::test]
    async fn list_and_filters() {
        let store = tmp_store(2);
        let mut p1 = Map::new();
        p1.insert("data".into(), Value::String("x".into()));
        p1.insert("user_id".into(), Value::String("alice".into()));
        let mut p2 = Map::new();
        p2.insert("data".into(), Value::String("y".into()));
        p2.insert("user_id".into(), Value::String("bob".into()));
        store
            .insert(
                vec![vec![1.0, 0.0], vec![0.0, 1.0]],
                vec!["a".into(), "b".into()],
                vec![p1, p2],
            )
            .await
            .unwrap();

        let mut f = SearchFilters::default();
        f.user_id = Some("alice".into());
        let (items, total) = store.list(Some(f), None).await.unwrap();
        assert_eq!(total, 1);
        assert_eq!(items[0].id, "a");
    }

    #[tokio::test]
    async fn user_id_round_trip() {
        let store = tmp_store(2);
        store.set_user_id("custom-user").await.unwrap();
        assert_eq!(store.get_user_id().await.unwrap(), "custom-user");
    }
}
