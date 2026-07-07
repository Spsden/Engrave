//! Flutter Rust Bridge surface.
//!
//! This module exposes a thin, FRB-friendly API over [`crate::Memory`] so that
//! `flutter_rust_bridge_codegen` can generate Dart bindings automatically. It is
//! gated behind the `frb` cargo feature so non-Flutter embedders pay nothing.
//!
//! Design rules (FRB v2 compatibility):
//! * public types use only owned primitives — `String`, `Vec`, `Option`, `f64`.
//! * no lifetime parameters, no `&str` on public items.
//! * all operations are `async fn` returning `Result<T, String>` (FRB maps the
//!   `Err(String)` to a Dart exception with a message).
//!
//! Complex internal types (`serde_json` maps, trait objects) are kept private
//! to [`crate::Memory`] and converted into the simple DTOs below at the seam.

#![cfg(feature = "frb")]

use std::sync::Arc;

use crate::config::PartialMemoryConfig;
use crate::memory::{
    AddMemoryOptions, Entity, GetAllMemoryOptions, Memory, MessageInput, SearchMemoryOptions,
};
use crate::types::{MemoryItem, SearchFilters, SearchResult};

/// A memory record as seen from Dart (all FRB-friendly primitive fields).
#[derive(Debug, Clone, Default, PartialEq)]
pub struct Mem0Item {
    /// Stable id of the memory.
    pub id: String,
    /// Human-readable memory text.
    pub memory: String,
    /// Relevance score for `search` results (`None` for `get_all`/`get`).
    pub score: Option<f64>,
    /// `user_id` scope, when the memory is user-scoped.
    pub user_id: Option<String>,
    /// `agent_id` scope, when set.
    pub agent_id: Option<String>,
    /// `run_id` scope, when set.
    pub run_id: Option<String>,
    /// ISO-8601 creation timestamp, when available.
    pub created_at: Option<String>,
    /// ISO-8601 last-update timestamp, when available.
    pub updated_at: Option<String>,
    /// Free-form metadata as a JSON string (FRB can't carry arbitrary maps).
    pub metadata_json: Option<String>,
}

/// A search / list result envelope.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct Mem0Result {
    pub results: Vec<Mem0Item>,
}

/// Options for adding memories from Dart.
#[derive(Debug, Clone, Default)]
pub struct Mem0AddOptions {
    pub user_id: Option<String>,
    pub agent_id: Option<String>,
    pub run_id: Option<String>,
    /// When `false`, skip LLM extraction and store messages verbatim.
    pub infer: Option<bool>,
    /// Extra metadata as a JSON object string, e.g. `{"topic":"work"}`.
    pub metadata_json: Option<String>,
}

/// The handle Dart holds to a running memory engine.
pub struct Mem0Api {
    inner: Arc<Memory>,
}

impl Mem0Api {
    /// Open a memory engine from a JSON config string.
    ///
    /// The config schema matches the TS `MemoryConfig` (camelCase or snake_case
    /// keys both accepted by the merger). Example:
    /// `{"llm":{"provider":"openai","config":{"apiKey":"sk-..."}},
    ///   "embedder":{"provider":"openai"},
    ///   "vectorStore":{"provider":"memory"}}`
    pub fn open(config_json: String) -> Result<Self, String> {
        let value = serde_json::from_str::<serde_json::Value>(&config_json)
            .map_err(|e| format!("invalid config JSON: {e}"))?;
        let partial = PartialMemoryConfig::from_json(value).map_err(err_string)?;
        let memory = Memory::new(partial).map_err(err_string)?;
        Ok(Self {
            inner: Arc::new(memory),
        })
    }

    /// Add a single text message to memory under the given scope.
    pub async fn add(&self, text: String, options: Mem0AddOptions) -> Result<Mem0Result, String> {
        let opts = AddMemoryOptions {
            entity: Entity {
                user_id: options.user_id,
                agent_id: options.agent_id,
                run_id: options.run_id,
            },
            infer: options.infer,
            metadata: options
                .metadata_json
                .as_deref()
                .and_then(parse_metadata_map),
            ..Default::default()
        };
        let res = self
            .inner
            .add(MessageInput::String(text), opts)
            .await
            .map_err(err_string)?;
        Ok(convert_result(res))
    }

    /// Hybrid search (semantic + BM25 + entity boost).
    pub async fn search(
        &self,
        query: String,
        user_id: Option<String>,
        agent_id: Option<String>,
        run_id: Option<String>,
        top_k: Option<u32>,
        threshold: Option<f64>,
    ) -> Result<Mem0Result, String> {
        let res = self
            .inner
            .search(
                &query,
                SearchMemoryOptions {
                    filters: Some(SearchFilters {
                        user_id,
                        agent_id,
                        run_id,
                        ..Default::default()
                    }),
                    top_k,
                    threshold,
                    ..Default::default()
                },
            )
            .await
            .map_err(err_string)?;
        Ok(convert_result(res))
    }

    /// List all memories for a scope.
    pub async fn get_all(
        &self,
        user_id: Option<String>,
        agent_id: Option<String>,
        run_id: Option<String>,
        top_k: Option<u32>,
    ) -> Result<Mem0Result, String> {
        let res = self
            .inner
            .get_all(GetAllMemoryOptions {
                filters: Some(SearchFilters {
                    user_id,
                    agent_id,
                    run_id,
                    ..Default::default()
                }),
                top_k,
            })
            .await
            .map_err(err_string)?;
        Ok(convert_result(res))
    }

    /// Fetch a single memory by id.
    pub async fn get(&self, id: String) -> Result<Option<Mem0Item>, String> {
        let res = self.inner.get(&id).await.map_err(err_string)?;
        Ok(res.map(convert_item))
    }

    /// Update a memory's text.
    pub async fn update(&self, id: String, data: String) -> Result<String, String> {
        self.inner.update(&id, &data).await.map_err(err_string)
    }

    /// Delete a single memory.
    pub async fn delete(&self, id: String) -> Result<String, String> {
        self.inner.delete(&id).await.map_err(err_string)
    }

    /// Delete all memories for a scope.
    pub async fn delete_all(
        &self,
        user_id: Option<String>,
        agent_id: Option<String>,
        run_id: Option<String>,
    ) -> Result<String, String> {
        self.inner
            .delete_all(Entity {
                user_id,
                agent_id,
                run_id,
            })
            .await
            .map_err(err_string)
    }

    /// Wipe all memories, history, and entities.
    pub async fn reset(&self) -> Result<(), String> {
        self.inner.reset().await.map_err(err_string)
    }
}

// ---------------------------------------------------------------------------
// Conversions
// ---------------------------------------------------------------------------

fn convert_result(res: SearchResult) -> Mem0Result {
    Mem0Result {
        results: res.results.into_iter().map(convert_item).collect(),
    }
}

fn convert_item(item: MemoryItem) -> Mem0Item {
    Mem0Item {
        id: item.id,
        memory: item.memory,
        score: item.score,
        user_id: item
            .metadata
            .as_ref()
            .and_then(|m| m.get("user_id"))
            .and_then(|v| v.as_str())
            .map(str::to_string),
        agent_id: item
            .metadata
            .as_ref()
            .and_then(|m| m.get("agent_id"))
            .and_then(|v| v.as_str())
            .map(str::to_string),
        run_id: item
            .metadata
            .as_ref()
            .and_then(|m| m.get("run_id"))
            .and_then(|v| v.as_str())
            .map(str::to_string),
        created_at: item.created_at,
        updated_at: item.updated_at,
        metadata_json: item
            .metadata
            .as_ref()
            .map(|m| serde_json::to_string(m).unwrap_or_default()),
    }
}

fn parse_metadata_map(json: &str) -> Option<serde_json::Map<String, serde_json::Value>> {
    match serde_json::from_str::<serde_json::Value>(json) {
        Ok(serde_json::Value::Object(map)) => Some(map),
        _ => None,
    }
}

fn err_string(e: crate::utils::Mem0Error) -> String {
    e.to_string()
}
