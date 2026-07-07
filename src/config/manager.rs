//! Configuration merging & validation.
//!
//! 1:1 port of: [`mem0-ts/oss/src/config/manager.ts`](https://github.com/mem0ai/mem0/blob/main/mem0-ts/oss/src/config/manager.ts)
//!
//! The TypeScript `ConfigManager.mergeConfig` operates on loosely-typed objects
//! and reads both camelCase and snake_case keys (the latter come from the
//! Python SDK / OpenClaw configs). To preserve that behavior without exposing a
//! second public config type, JSON input is decoded into private input structs
//! and merged into the single public [`MemoryConfig`].

use serde::Deserialize;
use serde_json::{Map, Value};

use crate::config::defaults::default_memory_config;
use crate::types::{
    EmbeddingConfig, HistoryStoreConfig, HistoryStoreConnection, LlmConfig, MemoryConfig,
    ModelSpec, ProviderConfig, VectorStoreConfig,
};
use crate::utils::error::{Mem0Error, Result};

/// A loosely-typed `{ provider, config }` block in user JSON.
///
/// `config` is kept as a JSON map so the merger can honor both camelCase and
/// snake_case keys (e.g. `baseURL` / `lmstudio_base_url`, `topP` / `top_p`).
#[derive(Deserialize, Debug, Clone, Default)]
struct ProviderConfigInput {
    #[serde(default)]
    provider: Option<String>,
    #[serde(default)]
    config: Map<String, Value>,
}

/// A loosely-typed history-store block in user JSON.
#[derive(Deserialize, Debug, Clone, Default)]
struct HistoryStoreInput {
    #[serde(default)]
    provider: Option<String>,
    #[serde(default)]
    config: Map<String, Value>,
}

/// Private JSON input shape for [`MemoryConfig::from_json`].
#[derive(Deserialize, Debug, Clone, Default)]
struct MemoryConfigInput {
    #[serde(default)]
    version: Option<String>,

    #[serde(default)]
    embedder: Option<ProviderConfigInput>,

    #[serde(default, alias = "vectorStore")]
    vector_store: Option<ProviderConfigInput>,

    #[serde(default)]
    llm: Option<ProviderConfigInput>,

    #[serde(default, alias = "historyStore")]
    history_store: Option<HistoryStoreInput>,

    #[serde(default, alias = "disableHistory")]
    disable_history: Option<bool>,

    #[serde(default, alias = "historyDbPath")]
    history_db_path: Option<String>,

    #[serde(default, alias = "customInstructions")]
    custom_instructions: Option<String>,
}

impl MemoryConfigInput {
    fn from_json(value: Value) -> Result<Self> {
        serde_json::from_value(value).map_err(Mem0Error::from)
    }
}

/// Mirrors the `ConfigManager` class in the TS source.
pub struct ConfigManager;

impl ConfigManager {
    /// Merge a user configuration over the defaults and validate it.
    ///
    /// Direct equivalent of `ConfigManager.mergeConfig(userConfig)`.
    pub fn merge_config(user: MemoryConfig) -> Result<MemoryConfig> {
        Self::merge_json(serde_json::to_value(user).map_err(Mem0Error::from)?)
    }

    /// Decode loose JSON, merge it over defaults, and validate the result.
    pub fn merge_json(value: Value) -> Result<MemoryConfig> {
        Self::merge_input(MemoryConfigInput::from_json(value)?)
    }

    fn merge_input(user: MemoryConfigInput) -> Result<MemoryConfig> {
        let defaults = default_memory_config();

        // ---- embedder ----------------------------------------------------
        let embedder_provider = user
            .embedder
            .as_ref()
            .and_then(|e| e.provider.clone())
            .unwrap_or_else(|| defaults.embedder.provider.clone());

        let embedder_config = {
            let default_conf = &defaults.embedder.config;
            let user_conf = user.embedder.as_ref().map(|e| &e.config);
            let user_map = user_conf.cloned().unwrap_or_default();

            // finalModel: default unless the user supplied a string or object.
            let final_model = model_from_user_or_default(&user_map, &default_conf.model);

            // baseURL: userConf.baseURL ?? lmstudio_base_url ?? url
            let base_url =
                first_present_str(&user_map, &["baseURL", "lmstudio_base_url", "url"]).cloned();

            let embedding_dims = first_present_u32(&user_map, &["embeddingDims", "embedding_dims"]);

            EmbeddingConfig {
                api_key: user_map
                    .get("apiKey")
                    .and_then(|v| v.as_str())
                    .map(str::to_string)
                    .or_else(|| default_conf.api_key.clone()),
                model: final_model,
                base_url,
                url: user_map
                    .get("url")
                    .and_then(|v| v.as_str())
                    .map(str::to_string),
                embedding_dims,
                model_properties: map_field_or_default(
                    &user_map,
                    "modelProperties",
                    default_conf.model_properties.clone(),
                ),
            }
        };

        // ---- vectorStore -------------------------------------------------
        let vector_store_provider = user
            .vector_store
            .as_ref()
            .and_then(|v| v.provider.clone())
            .unwrap_or_else(|| defaults.vector_store.provider.clone());

        let vector_store_config = {
            let default_conf = &defaults.vector_store.config;
            let user_map = user
                .vector_store
                .as_ref()
                .map(|v| v.config.clone())
                .unwrap_or_default();

            // explicitDimension = userConf.dimension || embedder.config.embeddingDims || undefined
            let explicit_dimension = user_map
                .get("dimension")
                .and_then(|v| v.as_u64())
                .map(|n| n as u32)
                .or_else(|| embedder_config.embedding_dims);

            let collection_name = user_map
                .get("collectionName")
                .and_then(|v| v.as_str())
                .map(str::to_string)
                .or_else(|| default_conf.collection_name.clone());

            // Reproduce the TS passthrough: every other user key is preserved.
            // Known structural keys are pulled out into typed fields above.
            let mut extra = Map::new();
            for (k, v) in &user_map {
                if !matches!(
                    k.as_str(),
                    "collectionName" | "dimension" | "dbPath" | "client"
                ) {
                    extra.insert(k.clone(), v.clone());
                }
            }

            let db_path = user_map
                .get("dbPath")
                .and_then(|v| v.as_str())
                .map(str::to_string)
                .or_else(|| default_conf.db_path.clone());

            let client_present = user_map.contains_key("client");

            VectorStoreConfig {
                collection_name,
                dimension: explicit_dimension,
                db_path,
                client_present,
                extra,
            }
        };

        // ---- llm ---------------------------------------------------------
        let llm_provider = user
            .llm
            .as_ref()
            .and_then(|l| l.provider.clone())
            .unwrap_or_else(|| defaults.llm.provider.clone());

        let llm_config = {
            let default_conf = &defaults.llm.config;
            let user_map = user
                .llm
                .as_ref()
                .map(|l| l.config.clone())
                .unwrap_or_default();

            let final_model = model_from_user_or_default(&user_map, &default_conf.model);

            // baseURL: userConf.baseURL ?? lmstudio_base_url ?? url ?? default.baseURL
            let base_url = first_present_str(&user_map, &["baseURL", "lmstudio_base_url", "url"])
                .cloned()
                .or_else(|| default_conf.base_url.clone());

            let temperature =
                first_present_f32(&user_map, &["temperature"]).or(default_conf.temperature);
            let top_p = first_present_f32(&user_map, &["topP", "top_p"]).or(default_conf.top_p);
            let max_tokens = first_present_u32(&user_map, &["maxTokens", "max_tokens"])
                .or(default_conf.max_tokens);
            let timeout = first_present_u64(&user_map, &["timeout"]).or(default_conf.timeout);

            LlmConfig {
                provider: Some(llm_provider.clone()),
                base_url,
                url: user_map
                    .get("url")
                    .and_then(|v| v.as_str())
                    .map(str::to_string),
                config: default_conf.config.clone(),
                api_key: user_map
                    .get("apiKey")
                    .and_then(|v| v.as_str())
                    .map(str::to_string)
                    .or_else(|| default_conf.api_key.clone()),
                model: final_model,
                model_properties: map_field_or_default(
                    &user_map,
                    "modelProperties",
                    default_conf.model_properties.clone(),
                ),
                temperature,
                top_p,
                max_tokens,
                timeout,
            }
        };

        // ---- historyDbPath ----------------------------------------------
        let history_db_path = user
            .history_db_path
            .clone()
            .or_else(|| {
                user.history_store
                    .as_ref()
                    .and_then(|h| h.config.get("historyDbPath"))
                    .and_then(|v| v.as_str())
                    .map(str::to_string)
            })
            .or_else(|| {
                defaults
                    .history_store
                    .as_ref()
                    .and_then(|h| h.config.history_db_path.clone())
            });

        // ---- historyStore ------------------------------------------------
        let default_history_store =
            defaults
                .history_store
                .clone()
                .unwrap_or_else(|| HistoryStoreConfig {
                    provider: "sqlite".to_string(),
                    config: HistoryStoreConnection {
                        history_db_path: Some("memory.db".to_string()),
                        ..Default::default()
                    },
                });

        let history_provider = user
            .history_store
            .as_ref()
            .and_then(|h| h.provider.clone())
            .unwrap_or_else(|| default_history_store.provider.clone());

        let is_sqlite = history_provider.eq_ignore_ascii_case("sqlite");

        let mut merged_history_config = Map::new();
        if is_sqlite {
            if let Some(path) = &default_history_store.config.history_db_path {
                merged_history_config
                    .insert("historyDbPath".to_string(), Value::String(path.clone()));
            }
            if is_sqlite {
                if let Some(top_level) = &user.history_db_path {
                    merged_history_config.insert(
                        "historyDbPath".to_string(),
                        Value::String(top_level.clone()),
                    );
                }
            }
        }
        if let Some(user_hist) = &user.history_store {
            for (k, v) in &user_hist.config {
                merged_history_config.insert(k.clone(), v.clone());
            }
        }

        let history_connection = HistoryStoreConnection {
            history_db_path: merged_history_config
                .get("historyDbPath")
                .and_then(|v| v.as_str())
                .map(str::to_string),
            supabase_url: merged_history_config
                .get("supabaseUrl")
                .and_then(|v| v.as_str())
                .map(str::to_string),
            supabase_key: merged_history_config
                .get("supabaseKey")
                .and_then(|v| v.as_str())
                .map(str::to_string),
            table_name: merged_history_config
                .get("tableName")
                .and_then(|v| v.as_str())
                .map(str::to_string),
            extra: {
                let mut extra = Map::new();
                for (k, v) in &merged_history_config {
                    if !matches!(
                        k.as_str(),
                        "historyDbPath" | "supabaseUrl" | "supabaseKey" | "tableName"
                    ) {
                        extra.insert(k.clone(), v.clone());
                    }
                }
                extra
            },
        };

        let history_store = HistoryStoreConfig {
            provider: history_provider,
            config: history_connection,
        };

        // ---- disableHistory ---------------------------------------------
        let disable_history = user.disable_history.or(defaults.disable_history);

        let merged = MemoryConfig {
            version: Some(user.version.clone().unwrap_or_else(|| {
                defaults
                    .version
                    .clone()
                    .unwrap_or_else(|| "v1.1".to_string())
            })),
            embedder: ProviderConfig {
                provider: embedder_provider,
                config: embedder_config,
            },
            vector_store: ProviderConfig {
                provider: vector_store_provider,
                config: vector_store_config,
            },
            llm: ProviderConfig {
                provider: llm_provider,
                config: llm_config,
            },
            history_store: Some(history_store),
            disable_history,
            history_db_path,
            custom_instructions: user.custom_instructions.clone(),
        };

        // Equivalent to `MemoryConfigSchema.parse(mergedConfig)` in TS.
        merged.validate()?;
        Ok(merged)
    }
}

impl MemoryConfig {
    /// Decode a user JSON config, merge it over [`MemoryConfig::default`], and
    /// validate the resulting canonical config.
    pub fn from_json(value: Value) -> Result<Self> {
        ConfigManager::merge_json(value)
    }

    /// Convenience constructor for callers that want the default config.
    pub fn empty() -> Self {
        Self::default()
    }
}

// ---------------------------------------------------------------------------
// Internal merge helpers
// ---------------------------------------------------------------------------

/// Resolve the `model` field: TS lets it be a string *or* an object.
fn model_from_user_or_default(
    user_map: &Map<String, Value>,
    default_model: &Option<ModelSpec>,
) -> Option<ModelSpec> {
    match user_map.get("model") {
        Some(Value::String(s)) => Some(ModelSpec::Named(s.clone())),
        Some(Value::Object(o)) => Some(ModelSpec::Custom(o.clone())),
        Some(other) => {
            // Non-string scalar — coerce to a named model to keep TS parity
            // (`typeof === "string"` branch would miss it; TS would store it as-is).
            Some(ModelSpec::Named(
                other.to_string().trim_matches('"').to_string(),
            ))
        }
        None => default_model.clone(),
    }
}

/// First non-null string value found at any of `keys` in `map`.
fn first_present_str<'a>(map: &'a Map<String, Value>, keys: &[&str]) -> Option<&'a String> {
    for k in keys {
        if let Some(Value::String(s)) = map.get(*k) {
            return Some(s);
        }
    }
    None
}

fn first_present_u32(map: &Map<String, Value>, keys: &[&str]) -> Option<u32> {
    for k in keys {
        if let Some(v) = map.get(*k) {
            if let Some(n) = v.as_u64() {
                return Some(n as u32);
            }
            if let Some(f) = v.as_f64() {
                return Some(f as u32);
            }
        }
    }
    None
}

fn first_present_u64(map: &Map<String, Value>, keys: &[&str]) -> Option<u64> {
    for k in keys {
        if let Some(v) = map.get(*k) {
            if let Some(n) = v.as_u64() {
                return Some(n);
            }
            if let Some(f) = v.as_f64() {
                return Some(f as u64);
            }
        }
    }
    None
}

fn first_present_f32(map: &Map<String, Value>, keys: &[&str]) -> Option<f32> {
    for k in keys {
        if let Some(v) = map.get(*k) {
            if let Some(f) = v.as_f64() {
                return Some(f as f32);
            }
        }
    }
    None
}

/// Clone a nested object field, falling back to `default_value` when absent.
fn map_field_or_default(
    map: &Map<String, Value>,
    key: &str,
    default_value: Option<Map<String, Value>>,
) -> Option<Map<String, Value>> {
    match map.get(key) {
        Some(Value::Object(o)) => Some(o.clone()),
        Some(_) => default_value,
        None => default_value,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    fn merge(json: Value) -> MemoryConfig {
        ConfigManager::merge_config(PartialMemoryConfig::from_json(json).unwrap()).unwrap()
    }

    #[test]
    fn empty_partial_yields_defaults() {
        let cfg = merge(json!({}));
        let defaults = default_memory_config();
        assert_eq!(cfg.version, defaults.version);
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
        // `top_p`, `max_tokens` (snake_case) map onto `topP` / `maxTokens`.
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
        // dimension auto-detected from embedder.embeddingDims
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
        // Top-level historyDbPath overrides the default.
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
        // Missing required `llm.provider` after partial provider resolution
        // is impossible because provider always defaults, so test an empty
        // provider override which is invalid.
        let result = ConfigManager::merge_config(
            PartialMemoryConfig::from_json(json!({
                "llm": { "provider": "  ", "config": {} }
            }))
            .unwrap(),
        );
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
        assert!(matches!(
            cfg.embedder.config.model,
            Some(ModelSpec::Custom(_))
        ));
    }
}
