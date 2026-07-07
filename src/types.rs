//! Core data models for the mem0 Rust port.
//!
//! 1:1 port of: [`mem0-ts/oss/src/types/index.ts`](https://github.com/mem0ai/mem0/blob/main/mem0-ts/oss/src/types/index.ts)
//!
//! Every TypeScript interface maps to a Rust `struct` (or `enum` where the TS
//! type was a discriminated union) with `#[derive(Serialize, Deserialize, Debug, Clone)]`.
//!
//! Fidelity notes:
//! * TS `Record<string, any>` / `any` → [`serde_json::Value`] or
//!   [`serde_json::Map`], preserving the dynamic shape.
//! * TS `string | any` for `model` → [`ModelSpec`], an untagged enum that
//!   deserializes from either a plain name or a custom model descriptor object.
//! * TS's `z.object(...).parse(cfg)` runtime validation → [`MemoryConfig::validate`].

use serde::{Deserialize, Serialize};

use crate::utils::error::{Mem0Error, Result};

/// A single multi-modal message part (mirrors `MultiModalMessages`).
///
/// In the TS source this is narrowed to `type: "image_url"`; we keep the same
/// shape so serialized payloads are byte-identical across the two ecosystems.
#[derive(Serialize, Deserialize, Debug, Clone, PartialEq, Eq)]
pub struct MultiModalMessage {
    #[serde(rename = "type")]
    pub kind: String,
    pub image_url: ImageUrl,
}

/// The `image_url` sub-object on a [`MultiModalMessage`].
#[derive(Serialize, Deserialize, Debug, Clone, PartialEq, Eq)]
pub struct ImageUrl {
    pub url: String,
}

/// The content of a chat [`Message`] — either plain text or a multi-modal part.
///
/// Mirrors `content: string | MultiModalMessages`. Serialized untagged so a
/// plain JSON string decodes as [`MessageContent::Text`] and an object decodes
/// as [`MessageContent::MultiModal`].
#[derive(Serialize, Deserialize, Debug, Clone, PartialEq, Eq)]
#[serde(untagged)]
pub enum MessageContent {
    /// Plain-text content (`content: "hello"`).
    Text(String),
    /// Multi-modal content (`content: { type: "image_url", ... }`).
    MultiModal(MultiModalMessage),
}

impl Default for MessageContent {
    fn default() -> Self {
        Self::Text(String::new())
    }
}

impl From<String> for MessageContent {
    fn from(value: String) -> Self {
        Self::Text(value)
    }
}

impl From<&str> for MessageContent {
    fn from(value: &str) -> Self {
        Self::Text(value.to_string())
    }
}

/// A single chat message exchanged with an LLM (mirrors `Message`).
#[derive(Serialize, Deserialize, Debug, Clone, PartialEq, Eq, Default)]
pub struct Message {
    /// `system` | `user` | `assistant` | `tool` (kept as a free-form string to
    /// stay forward-compatible with provider-specific roles).
    pub role: String,
    pub content: MessageContent,
}

impl Message {
    /// Build a plain-text message.
    #[inline]
    pub fn text(role: impl Into<String>, content: impl Into<String>) -> Self {
        Self {
            role: role.into(),
            content: MessageContent::Text(content.into()),
        }
    }

    /// Best-effort extraction of the message body as a `&str`.
    pub fn content_str(&self) -> &str {
        match &self.content {
            MessageContent::Text(s) => s.as_str(),
            MessageContent::MultiModal(m) => m.image_url.url.as_str(),
        }
    }
}

/// A model reference that may be either a name (`"gpt-5-mini"`) or a custom
/// descriptor object (e.g. a local HuggingFace model spec).
///
/// Mirrors TS `model?: string | any`. The untagged representation means it
/// round-trips through JSON exactly as the TS value would.
#[derive(Serialize, Deserialize, Debug, Clone, PartialEq)]
#[serde(untagged)]
pub enum ModelSpec {
    /// A plain model identifier, e.g. `"gpt-5-mini"`.
    Named(String),
    /// A custom model descriptor (provider-specific object).
    Custom(serde_json::Map<String, serde_json::Value>),
}

impl Default for ModelSpec {
    fn default() -> Self {
        Self::Named(String::new())
    }
}

impl ModelSpec {
    /// Returns the model name if this is a [`ModelSpec::Named`], else `None`.
    pub fn name(&self) -> Option<&str> {
        match self {
            ModelSpec::Named(s) => Some(s.as_str()),
            ModelSpec::Custom(_) => None,
        }
    }
}

impl From<String> for ModelSpec {
    fn from(value: String) -> Self {
        Self::Named(value)
    }
}

impl From<&str> for ModelSpec {
    fn from(value: &str) -> Self {
        Self::Named(value.to_string())
    }
}

/// Configuration for an embedding provider (mirrors `EmbeddingConfig`).
#[derive(Serialize, Deserialize, Debug, Clone, Default, PartialEq)]
pub struct EmbeddingConfig {
    #[serde(skip_serializing_if = "Option::is_none", default)]
    pub api_key: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none", default)]
    pub model: Option<ModelSpec>,
    /// TS `baseURL` — serialized as `baseURL` to match the TS wire format.
    #[serde(rename = "baseURL", skip_serializing_if = "Option::is_none", default)]
    pub base_url: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none", default)]
    pub url: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none", default)]
    pub embedding_dims: Option<u32>,
    /// TS `modelProperties` — arbitrary provider-specific knobs.
    #[serde(
        rename = "modelProperties",
        skip_serializing_if = "Option::is_none",
        default
    )]
    pub model_properties: Option<serde_json::Map<String, serde_json::Value>>,
}

/// Configuration for a vector store (mirrors `VectorStoreConfig`).
///
/// The TS interface uses `[key: string]: any` for passthrough; the `extra` map
/// (flattened during (de)serialization) preserves those unknown keys.
#[derive(Serialize, Deserialize, Debug, Clone, Default, PartialEq)]
pub struct VectorStoreConfig {
    #[serde(
        rename = "collectionName",
        skip_serializing_if = "Option::is_none",
        default
    )]
    pub collection_name: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none", default)]
    pub dimension: Option<u32>,
    #[serde(rename = "dbPath", skip_serializing_if = "Option::is_none", default)]
    pub db_path: Option<String>,
    /// A pre-built client instance is not serializable across the FFI
    /// boundary; it is held only in-memory via the factory layer. Kept here
    /// for structural parity with the TS type.
    #[serde(skip)]
    pub client_present: bool,
    /// Passthrough for any provider-specific keys (matches TS passthrough).
    #[serde(flatten)]
    pub extra: serde_json::Map<String, serde_json::Value>,
}

/// Configuration for the history store (mirrors `HistoryStoreConfig`).
#[derive(Serialize, Deserialize, Debug, Clone, Default, PartialEq)]
pub struct HistoryStoreConfig {
    pub provider: String,
    pub config: HistoryStoreConnection,
}

/// The connection sub-object of [`HistoryStoreConfig`].
#[derive(Serialize, Deserialize, Debug, Clone, Default, PartialEq)]
pub struct HistoryStoreConnection {
    #[serde(
        rename = "historyDbPath",
        skip_serializing_if = "Option::is_none",
        default
    )]
    pub history_db_path: Option<String>,
    #[serde(
        rename = "supabaseUrl",
        skip_serializing_if = "Option::is_none",
        default
    )]
    pub supabase_url: Option<String>,
    #[serde(
        rename = "supabaseKey",
        skip_serializing_if = "Option::is_none",
        default
    )]
    pub supabase_key: Option<String>,
    #[serde(rename = "tableName", skip_serializing_if = "Option::is_none", default)]
    pub table_name: Option<String>,
    /// Passthrough for provider-specific keys.
    #[serde(flatten)]
    pub extra: serde_json::Map<String, serde_json::Value>,
}

/// Configuration for an LLM provider (mirrors `LLMConfig`).
#[derive(Serialize, Deserialize, Debug, Clone, Default, PartialEq)]
pub struct LlmConfig {
    #[serde(skip_serializing_if = "Option::is_none", default)]
    pub provider: Option<String>,
    #[serde(rename = "baseURL", skip_serializing_if = "Option::is_none", default)]
    pub base_url: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none", default)]
    pub url: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none", default)]
    pub config: Option<serde_json::Map<String, serde_json::Value>>,
    #[serde(skip_serializing_if = "Option::is_none", default)]
    pub api_key: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none", default)]
    pub model: Option<ModelSpec>,
    #[serde(
        rename = "modelProperties",
        skip_serializing_if = "Option::is_none",
        default
    )]
    pub model_properties: Option<serde_json::Map<String, serde_json::Value>>,
    #[serde(skip_serializing_if = "Option::is_none", default)]
    pub timeout: Option<u64>,
    #[serde(skip_serializing_if = "Option::is_none", default)]
    pub temperature: Option<f32>,
    #[serde(rename = "topP", skip_serializing_if = "Option::is_none", default)]
    pub top_p: Option<f32>,
    #[serde(rename = "maxTokens", skip_serializing_if = "Option::is_none", default)]
    pub max_tokens: Option<u32>,
}

/// Top-level memory configuration (mirrors `MemoryConfig`).
#[derive(Serialize, Deserialize, Debug, Clone, PartialEq)]
pub struct MemoryConfig {
    #[serde(skip_serializing_if = "Option::is_none", default)]
    pub version: Option<String>,
    pub embedder: ProviderConfig<EmbeddingConfig>,
    #[serde(rename = "vectorStore")]
    pub vector_store: ProviderConfig<VectorStoreConfig>,
    pub llm: ProviderConfig<LlmConfig>,
    #[serde(
        rename = "historyStore",
        skip_serializing_if = "Option::is_none",
        default
    )]
    pub history_store: Option<HistoryStoreConfig>,
    #[serde(
        rename = "disableHistory",
        skip_serializing_if = "Option::is_none",
        default
    )]
    pub disable_history: Option<bool>,
    #[serde(
        rename = "historyDbPath",
        skip_serializing_if = "Option::is_none",
        default
    )]
    pub history_db_path: Option<String>,
    #[serde(
        rename = "customInstructions",
        skip_serializing_if = "Option::is_none",
        default
    )]
    pub custom_instructions: Option<String>,
}

impl Default for MemoryConfig {
    fn default() -> Self {
        let api_key = std::env::var("OPENAI_API_KEY").unwrap_or_default();
        Self {
            version: Some("v1.1".to_string()),
            embedder: ProviderConfig {
                provider: "openai".to_string(),
                config: EmbeddingConfig {
                    api_key: Some(api_key.clone()),
                    model: Some(ModelSpec::Named("text-embedding-3-small".to_string())),
                    ..Default::default()
                },
            },
            vector_store: ProviderConfig {
                provider: "memory".to_string(),
                config: VectorStoreConfig {
                    collection_name: Some("memories".to_string()),
                    dimension: Some(1536),
                    ..Default::default()
                },
            },
            llm: ProviderConfig {
                provider: "openai".to_string(),
                config: LlmConfig {
                    base_url: Some("https://api.openai.com/v1".to_string()),
                    api_key: Some(api_key),
                    model: Some(ModelSpec::Named("gpt-5-mini".to_string())),
                    ..Default::default()
                },
            },
            history_store: Some(HistoryStoreConfig {
                provider: "sqlite".to_string(),
                config: HistoryStoreConnection {
                    history_db_path: Some("memory.db".to_string()),
                    ..Default::default()
                },
            }),
            disable_history: Some(false),
            history_db_path: Some("memory.db".to_string()),
            custom_instructions: None,
        }
    }
}

/// Generic `{ provider, config }` wrapper used by every sub-config block.
///
/// Mirrors the repeated `{ provider: string; config: X }` shape in the TS types.
#[derive(Serialize, Deserialize, Debug, Clone, PartialEq, Eq)]
pub struct ProviderConfig<T> {
    pub provider: String,
    pub config: T,
}

impl<T> ProviderConfig<T> {
    #[inline]
    pub fn new(provider: impl Into<String>, config: T) -> Self {
        Self {
            provider: provider.into(),
            config,
        }
    }
}

impl<T: Default> Default for ProviderConfig<T> {
    fn default() -> Self {
        Self {
            provider: String::new(),
            config: T::default(),
        }
    }
}

/// A single memory record returned to the caller (mirrors `MemoryItem`).
#[derive(Serialize, Deserialize, Debug, Clone, Default, PartialEq)]
pub struct MemoryItem {
    pub id: String,
    pub memory: String,
    #[serde(skip_serializing_if = "Option::is_none", default)]
    pub hash: Option<String>,
    /// ISO-8601 timestamp string (matches TS `createdAt`).
    #[serde(rename = "createdAt", skip_serializing_if = "Option::is_none", default)]
    pub created_at: Option<String>,
    #[serde(rename = "updatedAt", skip_serializing_if = "Option::is_none", default)]
    pub updated_at: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none", default)]
    pub score: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none", default)]
    pub metadata: Option<serde_json::Map<String, serde_json::Value>>,
    #[serde(
        rename = "attributedTo",
        skip_serializing_if = "Option::is_none",
        default
    )]
    pub attributed_to: Option<String>,
}

/// Filter clause used to scope a query (mirrors `SearchFilters`).
///
/// The three first-class entity keys (`user_id`, `agent_id`, `run_id`) are
/// typed explicitly; any other keys flow through the flattened `extra` map,
/// reproducing the TS `[key: string]: any` passthrough.
#[derive(Serialize, Deserialize, Debug, Clone, Default, PartialEq)]
pub struct SearchFilters {
    #[serde(rename = "user_id", skip_serializing_if = "Option::is_none", default)]
    pub user_id: Option<String>,
    #[serde(rename = "agent_id", skip_serializing_if = "Option::is_none", default)]
    pub agent_id: Option<String>,
    #[serde(rename = "run_id", skip_serializing_if = "Option::is_none", default)]
    pub run_id: Option<String>,
    #[serde(flatten)]
    pub extra: serde_json::Map<String, serde_json::Value>,
}

impl SearchFilters {
    /// Build an empty filter set.
    pub fn new() -> Self {
        Self::default()
    }

    /// Returns `true` when no scoping key (explicit or extra) is present.
    pub fn is_empty(&self) -> bool {
        self.user_id.is_none()
            && self.agent_id.is_none()
            && self.run_id.is_none()
            && self.extra.is_empty()
    }
}

/// The envelope returned by `search` / `getAll` (mirrors `SearchResult`).
#[derive(Serialize, Deserialize, Debug, Clone, Default, PartialEq)]
pub struct SearchResult {
    pub results: Vec<MemoryItem>,
}

/// A raw hit from the vector store before promotion to [`MemoryItem`]
/// (mirrors `VectorStoreResult`).
#[derive(Serialize, Deserialize, Debug, Clone, Default, PartialEq)]
pub struct VectorStoreResult {
    pub id: String,
    pub payload: serde_json::Map<String, serde_json::Value>,
    #[serde(skip_serializing_if = "Option::is_none", default)]
    pub score: Option<f64>,
}

impl MemoryConfig {
    /// Validate the merged configuration.
    ///
    /// This is the Rust equivalent of running `MemoryConfigSchema.parse(cfg)`
    /// in TypeScript: it checks that required nested `provider` strings are
    /// present and non-empty. Field *types* are already enforced by serde at
    /// the decoding boundary, so only value-level invariants remain.
    pub fn validate(&self) -> Result<()> {
        if self.embedder.provider.trim().is_empty() {
            return Err(Mem0Error::config(
                "`embedder.provider` is required and must be non-empty",
            ));
        }
        if self.vector_store.provider.trim().is_empty() {
            return Err(Mem0Error::config(
                "`vectorStore.provider` is required and must be non-empty",
            ));
        }
        if self.llm.provider.trim().is_empty() {
            return Err(Mem0Error::config(
                "`llm.provider` is required and must be non-empty",
            ));
        }
        if let Some(h) = &self.history_store {
            if h.provider.trim().is_empty() {
                return Err(Mem0Error::config(
                    "`historyStore.provider` must be non-empty when historyStore is set",
                ));
            }
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn message_text_helper_builds_plain_message() {
        let m = Message::text("user", "hello");
        assert_eq!(m.role, "user");
        assert_eq!(m.content_str(), "hello");
    }

    #[test]
    fn message_content_round_trips_text_and_multimodal() {
        let text: MessageContent = serde_json::from_str("\"hi\"").unwrap();
        assert_eq!(text, MessageContent::Text("hi".into()));

        let mm: MessageContent = serde_json::from_value(json!({
            "type": "image_url",
            "image_url": { "url": "https://x/a.png" }
        }))
        .unwrap();
        match mm {
            MessageContent::MultiModal(m) => {
                assert_eq!(m.image_url.url, "https://x/a.png");
            }
            _ => panic!("expected multimodal"),
        }
    }

    #[test]
    fn model_spec_decodes_from_string_or_object() {
        let named: ModelSpec = serde_json::from_str("\"gpt-5-mini\"").unwrap();
        assert_eq!(named.name(), Some("gpt-5-mini"));

        let custom: ModelSpec =
            serde_json::from_value(json!({ "id": "Qwen2.5-3B", "quant": "q4" })).unwrap();
        assert!(matches!(custom, ModelSpec::Custom(_)));
    }

    #[test]
    fn search_filters_preserves_extra_keys() {
        let f: SearchFilters =
            serde_json::from_value(json!({ "user_id": "u1", "topic": "rust" })).unwrap();
        assert_eq!(f.user_id.as_deref(), Some("u1"));
        assert!(f.extra.contains_key("topic"));
        assert!(!f.is_empty());

        assert!(SearchFilters::new().is_empty());
    }

    #[test]
    fn vector_store_config_preserves_passthrough_keys() {
        let c: VectorStoreConfig =
            serde_json::from_value(json!({ "collectionName": "mem", "host": "localhost" }))
                .unwrap();
        assert_eq!(c.collection_name.as_deref(), Some("mem"));
        assert!(c.extra.contains_key("host"));
    }

    #[test]
    fn config_validate_rejects_missing_providers() {
        let mut cfg = MemoryConfig::default();
        let err = cfg.validate().unwrap_err();
        assert!(err.to_string().contains("embedder.provider"));

        cfg.embedder.provider = "openai".into();
        cfg.vector_store.provider = "memory".into();
        cfg.llm.provider = "openai".into();
        cfg.validate().unwrap();
    }

    #[test]
    fn config_validate_rejects_empty_history_provider() {
        let mut cfg = MemoryConfig::default();
        cfg.embedder.provider = "openai".into();
        cfg.vector_store.provider = "memory".into();
        cfg.llm.provider = "openai".into();
        cfg.history_store = Some(HistoryStoreConfig {
            provider: "  ".into(),
            config: HistoryStoreConnection::default(),
        });
        let err = cfg.validate().unwrap_err();
        assert!(err.to_string().contains("historyStore.provider"));
    }

    #[test]
    fn memory_item_round_trips_through_json() {
        let item = MemoryItem {
            id: "abc".into(),
            memory: "likes rust".into(),
            created_at: Some("2026-01-01T00:00:00Z".into()),
            score: Some(0.9),
            ..Default::default()
        };
        let json = serde_json::to_string(&item).unwrap();
        let back: MemoryItem = serde_json::from_str(&json).unwrap();
        assert_eq!(item, back);
        // camelCase wire keys are preserved.
        assert!(json.contains("\"createdAt\""));
        assert!(json.contains("\"memory\""));
    }
}
