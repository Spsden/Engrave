//! Configuration defaulting and validation.
//!
//! Rust has one public config type: [`MemoryConfig`]. Callers either build that
//! object directly and pass it to `Memory::new`, or decode loose JSON with
//! [`MemoryConfig::from_json`]. Missing fields are filled from
//! [`MemoryConfig::default`].

use serde_json::{Map, Value};

use crate::types::MemoryConfig;
use crate::utils::error::{Mem0Error, Result};

/// Small compatibility wrapper for callers that still prefer the old
/// `ConfigManager::mergeConfig` spelling.
pub struct ConfigManager;

impl ConfigManager {
    /// Fill missing fields in a typed config from [`MemoryConfig::default`].
    pub fn merge_config(config: MemoryConfig) -> Result<MemoryConfig> {
        config.with_defaults()
    }

    /// Decode loose JSON, fill missing fields, and validate.
    pub fn merge_json(value: Value) -> Result<MemoryConfig> {
        MemoryConfig::from_json(value)
    }
}

impl MemoryConfig {
    /// Decode a user JSON config, fill missing fields from defaults, and
    /// validate the resulting canonical config.
    pub fn from_json(mut value: Value) -> Result<Self> {
        normalize_config_keys(&mut value);
        inherit_embedding_dimension(&mut value);
        inherit_history_db_path(&mut value);

        let mut merged = serde_json::to_value(Self::default()).map_err(Mem0Error::from)?;
        deep_merge(&mut merged, value);

        let config: Self = serde_json::from_value(merged).map_err(Mem0Error::from)?;
        config.validate()?;
        Ok(config)
    }

    /// Fill any missing optional fields in a typed config from defaults.
    pub fn with_defaults(self) -> Result<Self> {
        let mut value = serde_json::to_value(self).map_err(Mem0Error::from)?;
        normalize_config_keys(&mut value);
        inherit_embedding_dimension(&mut value);
        inherit_history_db_path(&mut value);

        let mut merged = serde_json::to_value(Self::default()).map_err(Mem0Error::from)?;
        deep_merge(&mut merged, value);

        let config: Self = serde_json::from_value(merged).map_err(Mem0Error::from)?;
        config.validate()?;
        Ok(config)
    }

    /// Convenience constructor for callers that want the default config.
    pub fn empty() -> Self {
        Self::default()
    }
}

fn deep_merge(base: &mut Value, overlay: Value) {
    match (base, overlay) {
        (Value::Object(base), Value::Object(overlay)) => {
            for (key, value) in overlay {
                match base.get_mut(&key) {
                    Some(existing) => deep_merge(existing, value),
                    None => {
                        base.insert(key, value);
                    }
                }
            }
        }
        (base, overlay) => *base = overlay,
    }
}

fn normalize_config_keys(value: &mut Value) {
    match value {
        Value::Object(map) => {
            rename_key(map, "vector_store", "vectorStore");
            rename_key(map, "history_store", "historyStore");
            rename_key(map, "disable_history", "disableHistory");
            rename_key(map, "history_db_path", "historyDbPath");
            rename_key(map, "custom_instructions", "customInstructions");
            rename_key(map, "api_key", "apiKey");
            rename_key(map, "base_url", "baseURL");
            rename_key(map, "model_properties", "modelProperties");
            rename_key(map, "embedding_dims", "embeddingDims");
            rename_key(map, "collection_name", "collectionName");
            rename_key(map, "db_path", "dbPath");
            rename_key(map, "top_p", "topP");
            rename_key(map, "max_tokens", "maxTokens");
            rename_key(map, "history_db_path", "historyDbPath");
            rename_key(map, "supabase_url", "supabaseUrl");
            rename_key(map, "supabase_key", "supabaseKey");
            rename_key(map, "table_name", "tableName");

            for child in map.values_mut() {
                normalize_config_keys(child);
            }
        }
        Value::Array(items) => {
            for item in items {
                normalize_config_keys(item);
            }
        }
        _ => {}
    }
}

fn rename_key(map: &mut Map<String, Value>, from: &str, to: &str) {
    if map.contains_key(to) {
        return;
    }
    if let Some(value) = map.remove(from) {
        map.insert(to.to_string(), value);
    }
}

fn inherit_embedding_dimension(value: &mut Value) {
    let Some(root) = value.as_object_mut() else {
        return;
    };

    let dims = root
        .get("embedder")
        .and_then(|v| v.get("config"))
        .and_then(|v| v.get("embeddingDims"))
        .and_then(|v| v.as_u64());
    let Some(dims) = dims else {
        return;
    };

    let vector_store = root
        .entry("vectorStore")
        .or_insert_with(|| Value::Object(Map::new()));
    let Some(vector_store) = vector_store.as_object_mut() else {
        return;
    };
    let config = vector_store
        .entry("config")
        .or_insert_with(|| Value::Object(Map::new()));
    let Some(config) = config.as_object_mut() else {
        return;
    };

    config
        .entry("dimension")
        .or_insert_with(|| Value::Number(dims.into()));
}

fn inherit_history_db_path(value: &mut Value) {
    let Some(root) = value.as_object_mut() else {
        return;
    };
    let Some(path) = root.get("historyDbPath").and_then(|v| v.as_str()) else {
        return;
    };
    let path = path.to_string();

    let history_store = root
        .entry("historyStore")
        .or_insert_with(|| Value::Object(Map::new()));
    let Some(history_store) = history_store.as_object_mut() else {
        return;
    };
    let config = history_store
        .entry("config")
        .or_insert_with(|| Value::Object(Map::new()));
    let Some(config) = config.as_object_mut() else {
        return;
    };

    config
        .entry("historyDbPath")
        .or_insert_with(|| Value::String(path));
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    fn merge(json: Value) -> MemoryConfig {
        MemoryConfig::from_json(json).unwrap()
    }

    #[test]
    fn empty_json_yields_defaults() {
        let cfg = merge(json!({}));
        assert_eq!(cfg.version.as_deref(), Some("v1.1"));
        assert_eq!(cfg.embedder.provider, "openai");
        assert_eq!(cfg.vector_store.provider, "memory");
        assert_eq!(cfg.llm.provider, "openai");
        assert_eq!(cfg.history_store.unwrap().provider, "sqlite");
    }

    #[test]
    fn user_overrides_take_precedence() {
        let cfg = merge(json!({
            "version": "v9.9",
            "embedder": { "provider": "ollama", "config": { "model": "nomic-embed" } },
            "llm": { "provider": "ollama", "config": { "model": "llama3", "temperature": 0.1 } }
        }));
        assert_eq!(cfg.version.as_deref(), Some("v9.9"));
        assert_eq!(cfg.embedder.provider, "ollama");
        assert_eq!(
            cfg.embedder.config.model.as_ref().and_then(|m| m.name()),
            Some("nomic-embed")
        );
        assert_eq!(cfg.llm.provider, "ollama");
        assert_eq!(cfg.llm.config.temperature, Some(0.1));
    }

    #[test]
    fn snake_case_keys_are_normalized() {
        let cfg = merge(json!({
            "llm": { "provider": "openai", "config": { "top_p": 0.5, "max_tokens": 128 } }
        }));
        assert_eq!(cfg.llm.config.top_p, Some(0.5));
        assert_eq!(cfg.llm.config.max_tokens, Some(128));
    }

    #[test]
    fn vector_store_dimension_falls_back_to_embedder_dims() {
        let cfg = merge(json!({
            "embedder": { "provider": "openai", "config": { "embeddingDims": 768 } },
            "vectorStore": { "provider": "memory", "config": {} }
        }));
        assert_eq!(cfg.vector_store.config.dimension, Some(768));
    }

    #[test]
    fn vector_store_explicit_dimension_wins() {
        let cfg = merge(json!({
            "embedder": { "provider": "openai", "config": { "embeddingDims": 768 } },
            "vectorStore": { "provider": "memory", "config": { "dimension": 512 } }
        }));
        assert_eq!(cfg.vector_store.config.dimension, Some(512));
    }

    #[test]
    fn history_db_path_precedence() {
        let cfg = merge(json!({ "historyDbPath": "/tmp/custom.db" }));
        assert_eq!(cfg.history_db_path.as_deref(), Some("/tmp/custom.db"));
        assert_eq!(
            cfg.history_store
                .as_ref()
                .unwrap()
                .config
                .history_db_path
                .as_deref(),
            Some("/tmp/custom.db")
        );
    }

    #[test]
    fn vector_store_passthrough_keys_preserved() {
        let cfg = merge(json!({
            "vectorStore": { "provider": "qdrant", "config": { "host": "localhost", "port": 6333 } }
        }));
        assert_eq!(cfg.vector_store.provider, "qdrant");
        assert!(cfg.vector_store.config.extra.contains_key("host"));
        assert!(cfg.vector_store.config.extra.contains_key("port"));
    }

    #[test]
    fn custom_instructions_pass_through() {
        let cfg = merge(json!({ "customInstructions": "Always be concise." }));
        assert_eq!(
            cfg.custom_instructions.as_deref(),
            Some("Always be concise.")
        );
    }

    #[test]
    fn invalid_config_is_rejected() {
        let result = MemoryConfig::from_json(json!({
            "llm": { "provider": "  ", "config": {} }
        }));
        assert!(result.is_err());
    }

    #[test]
    fn model_as_object_is_preserved() {
        let cfg = merge(json!({
            "embedder": {
                "provider": "langchain",
                "config": { "model": { "name": "custom-embedder", "dims": 384 } }
            }
        }));
        assert!(cfg.embedder.config.model.is_some());
    }
}
