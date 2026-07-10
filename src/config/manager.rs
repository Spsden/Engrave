//! Configuration decoding and validation.
//!
//! Rust has one public config type: [`MemoryConfig`]. Callers either build that
//! object directly and pass it to `Memory::new`, or decode snake_case JSON with
//! [`MemoryConfig::from_json`]. No runtime provider/model/path defaults are
//! injected; callers must specify the configuration they want.

use serde_json::Value;

use crate::types::MemoryConfig;
use crate::utils::error::{Mem0Error, Result};

/// Small compatibility wrapper for callers that still prefer the old
/// `ConfigManager::mergeConfig` spelling.
pub struct ConfigManager;

impl ConfigManager {
    /// Validate and return a typed config.
    pub fn merge_config(config: MemoryConfig) -> Result<MemoryConfig> {
        config.validate()?;
        Ok(config)
    }

    /// Decode snake_case JSON and validate.
    pub fn merge_json(value: Value) -> Result<MemoryConfig> {
        MemoryConfig::from_json(value)
    }
}

impl MemoryConfig {
    /// Decode snake_case user JSON config and validate it.
    pub fn from_json(value: Value) -> Result<Self> {
        let config: Self = serde_json::from_value(value).map_err(Mem0Error::from)?;
        config.validate()?;
        Ok(config)
    }

    /// Convenience constructor for callers that want an empty config object to
    /// fill explicitly.
    pub fn empty() -> Self {
        Self::default()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    fn full_config_json() -> Value {
        json!({
            "version": "v1",
            "embedder": {
                "provider": "openai",
                "config": {
                    "model": "text-embedding-3-small",
                    "base_url": "https://api.openai.com/v1",
                    "embedding_dims": 1536
                }
            },
            "vector_store": {
                "provider": "memory",
                "config": {
                    "collection_name": "memories",
                    "dimension": 1536,
                    "db_path": ":memory:"
                }
            },
            "llm": {
                "provider": "openai",
                "config": {
                    "model": "gpt-5-mini",
                    "base_url": "https://api.openai.com/v1"
                }
            },
            "history_store": {
                "provider": "sqlite",
                "config": {
                    "history_db_path": ":memory:"
                }
            },
            "disable_history": false
        })
    }

    fn merge(json: Value) -> MemoryConfig {
        MemoryConfig::from_json(json).unwrap()
    }

    #[test]
    fn empty_json_is_rejected() {
        assert!(MemoryConfig::from_json(json!({})).is_err());
    }

    #[test]
    fn full_json_is_accepted() {
        let cfg = merge(full_config_json());
        assert_eq!(cfg.version.as_deref(), Some("v1"));
        assert_eq!(cfg.embedder.provider, "openai");
        assert_eq!(
            cfg.embedder.config.model.as_ref().and_then(|m| m.name()),
            Some("text-embedding-3-small")
        );
        assert_eq!(cfg.vector_store.provider, "memory");
        assert_eq!(cfg.vector_store.config.dimension, Some(1536));
        assert_eq!(cfg.llm.provider, "openai");
        assert_eq!(cfg.history_store.unwrap().provider, "sqlite");
    }

    #[test]
    fn snake_case_keys_are_used_directly() {
        let mut raw = full_config_json();
        raw["llm"]["config"]["top_p"] = json!(0.5);
        raw["llm"]["config"]["max_tokens"] = json!(128);
        let cfg = merge(raw);
        assert_eq!(cfg.llm.config.top_p, Some(0.5));
        assert_eq!(cfg.llm.config.max_tokens, Some(128));
    }

    #[test]
    fn incompatible_embedding_and_vector_dimensions_are_rejected() {
        let mut raw = full_config_json();
        raw["vector_store"]["config"]["dimension"] = json!(512);
        let err = MemoryConfig::from_json(raw).unwrap_err();
        assert!(err.to_string().contains("must match"));
    }

    #[test]
    fn history_store_must_be_specified_unless_disabled() {
        let mut raw = full_config_json();
        raw.as_object_mut().unwrap().remove("history_store");
        let err = MemoryConfig::from_json(raw).unwrap_err();
        assert!(err.to_string().contains("history_store"));

        let mut raw = full_config_json();
        raw.as_object_mut().unwrap().remove("history_store");
        raw["disable_history"] = json!(true);
        let cfg = merge(raw);
        assert_eq!(cfg.disable_history, Some(true));
        assert!(cfg.history_store.is_none());
    }

    #[test]
    fn history_db_path_is_not_copied_to_history_store() {
        let mut raw = full_config_json();
        raw["history_db_path"] = json!("/tmp/top-level.db");
        let cfg = merge(raw);
        assert_eq!(cfg.history_db_path.as_deref(), Some("/tmp/top-level.db"));
        assert_eq!(
            cfg.history_store
                .as_ref()
                .unwrap()
                .config
                .history_db_path
                .as_deref(),
            Some(":memory:")
        );
    }

    #[test]
    fn vector_store_passthrough_keys_preserved() {
        let mut raw = full_config_json();
        raw["vector_store"]["config"]["host"] = json!("localhost");
        raw["vector_store"]["config"]["port"] = json!(6333);
        let cfg = merge(raw);
        assert!(cfg.vector_store.config.extra.contains_key("host"));
        assert!(cfg.vector_store.config.extra.contains_key("port"));
    }

    #[test]
    fn custom_instructions_pass_through() {
        let mut raw = full_config_json();
        raw["custom_instructions"] = json!("Always be concise.");
        let cfg = merge(raw);
        assert_eq!(
            cfg.custom_instructions.as_deref(),
            Some("Always be concise.")
        );
    }

    #[test]
    fn invalid_config_is_rejected() {
        let mut raw = full_config_json();
        raw["llm"]["provider"] = json!("  ");
        let result = MemoryConfig::from_json(raw);
        assert!(result.is_err());
    }

    #[test]
    fn model_as_object_is_preserved() {
        let mut raw = full_config_json();
        raw["embedder"]["provider"] = json!("langchain");
        raw["embedder"]["config"]["model"] = json!({ "name": "custom-embedder", "dims": 1536 });
        let cfg = merge(raw);
        assert!(cfg.embedder.config.model.is_some());
    }
}
