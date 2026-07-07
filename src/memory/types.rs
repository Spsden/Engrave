//! Memory-operation option types.
//!
//! 1:1 port of: [`mem0-ts/oss/src/memory/memory.types.ts`](https://github.com/mem0ai/mem0/blob/main/mem0-ts/oss/src/memory/memory.types.ts)

use serde::{Deserialize, Serialize};

use crate::types::SearchFilters;

/// Entity scoping shared by add/delete operations (mirrors `Entity`).
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct Entity {
    #[serde(rename = "userId", skip_serializing_if = "Option::is_none", default)]
    pub user_id: Option<String>,
    #[serde(rename = "agentId", skip_serializing_if = "Option::is_none", default)]
    pub agent_id: Option<String>,
    #[serde(rename = "runId", skip_serializing_if = "Option::is_none", default)]
    pub run_id: Option<String>,
}

/// Options accepted by `Memory::add` (mirrors `AddMemoryOptions`).
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct AddMemoryOptions {
    #[serde(flatten)]
    pub entity: Entity,
    #[serde(skip_serializing_if = "Option::is_none", default)]
    pub metadata: Option<serde_json::Map<String, serde_json::Value>>,
    #[serde(skip_serializing_if = "Option::is_none", default)]
    pub filters: Option<SearchFilters>,
    /// When `false`, skip the LLM extraction step (mirrors `infer`).
    #[serde(skip_serializing_if = "Option::is_none", default)]
    pub infer: Option<bool>,
    /// Optional timestamp for temporal retrieval (mirrors `timestamp`).
    #[serde(skip_serializing_if = "Option::is_none", default)]
    pub timestamp: Option<Timestamp>,
}

/// Options accepted by `Memory::search` (mirrors `SearchMemoryOptions`).
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct SearchMemoryOptions {
    #[serde(skip_serializing_if = "Option::is_none", default)]
    pub top_k: Option<u32>,
    #[serde(skip_serializing_if = "Option::is_none", default)]
    pub filters: Option<SearchFilters>,
    #[serde(skip_serializing_if = "Option::is_none", default)]
    pub threshold: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none", default)]
    pub explain: Option<bool>,
    #[serde(skip_serializing_if = "Option::is_none", default)]
    pub reference_date: Option<Timestamp>,
}

/// Options accepted by `Memory::getAll` (mirrors `GetAllMemoryOptions`).
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct GetAllMemoryOptions {
    #[serde(skip_serializing_if = "Option::is_none", default)]
    pub top_k: Option<u32>,
    #[serde(skip_serializing_if = "Option::is_none", default)]
    pub filters: Option<SearchFilters>,
}

/// Options accepted by `Memory::deleteAll` (mirrors `DeleteAllMemoryOptions`).
pub type DeleteAllMemoryOptions = Entity;

/// Options accepted by `Memory::updateProject` (mirrors `UpdateProjectOptions`).
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct UpdateProjectOptions {
    #[serde(skip_serializing_if = "Option::is_none", default)]
    pub decay: Option<bool>,
    /// Passthrough for future/proprietary keys (`[key: string]: any`).
    #[serde(flatten)]
    pub extra: serde_json::Map<String, serde_json::Value>,
}

/// A flexible timestamp that accepts an epoch millis number, an ISO string, or
/// a date — matching TS `number | string | Date | null`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(untagged)]
pub enum Timestamp {
    /// Epoch milliseconds (mirrors `number`).
    Millis(i64),
    /// ISO-8601 string (mirrors `string`).
    Iso(String),
}

impl Timestamp {
    /// Render as an ISO-8601 string for storage/retrieval.
    pub fn to_iso(&self) -> String {
        match self {
            Timestamp::Iso(s) => s.clone(),
            Timestamp::Millis(ms) => {
                use chrono::TimeZone;
                chrono::Utc
                    .timestamp_millis_opt(*ms)
                    .single()
                    .map(|t| t.to_rfc3339())
                    .unwrap_or_else(|| ms.to_string())
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn add_memory_options_accepts_entity_fields() {
        let opts: AddMemoryOptions =
            serde_json::from_value(json!({ "userId": "u1", "infer": false })).unwrap();
        assert_eq!(opts.entity.user_id.as_deref(), Some("u1"));
        assert_eq!(opts.infer, Some(false));
    }

    #[test]
    fn timestamp_renders_iso_from_millis() {
        let ts = Timestamp::Millis(0);
        assert!(ts.to_iso().starts_with("1970-01-01"));
    }

    #[test]
    fn timestamp_passes_through_iso() {
        let ts = Timestamp::Iso("2026-06-27T00:00:00Z".into());
        assert_eq!(ts.to_iso(), "2026-06-27T00:00:00Z");
    }

    #[test]
    fn update_project_options_supports_passthrough() {
        let opts: UpdateProjectOptions =
            serde_json::from_value(json!({ "decay": true, "rate": 0.5 })).unwrap();
        assert_eq!(opts.decay, Some(true));
        assert!(opts.extra.contains_key("rate"));
    }
}
